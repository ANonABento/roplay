"""HOT3D-Clips -> undistorted frames + ground-truth hand landmarks, for scoring hand trackers on
data they weren't trained on (scripts/vid2sim/hot3d_hands.py).

HOT3D (Meta, 2024; CC BY-SA sequences, CC BY-NC-SA hand annotations): egocentric Aria glasses,
people handling 33 objects. The Aria RGB camera (stream 214-1) is a fisheye; each kept frame is
warped to a pinhole camera (`--size` px, `--f` focal) so every tracker sees a normal image. Ground
truth: the UmeTrack hand model posed by the clip's annotations (no MANO licence needed), 20
landmarks in the canonical order (0-4 tips thumb..little, 5 wrist, then 3 per finger), in the
pinhole camera's frame, metres.

Needs `hand_tracking_toolkit` (Apache-2.0, github.com/facebookresearch/hand_tracking_toolkit).

    python scripts/vid2sim/hot3d_prep.py data/hot3d/clip-001849.tar ... --out data/hot3d/prep --every 5
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tars", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--f", type=float, default=450.0)
    ap.add_argument("--min-vis", type=float, default=0.5)
    a = ap.parse_args()
    import cv2
    import torch
    from PIL import Image
    from hand_tracking_toolkit import camera as htc
    from hand_tracking_toolkit.dataset import decode_hand_pose, warp_image
    from hand_tracking_toolkit.hand_models.umetrack_hand_model import forward_kinematics
    from hand_tracking_toolkit.hand_models.umetrack_hand_model import from_json as ume_from_json

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for tpath in a.tars:
        tar = tarfile.open(tpath)
        names = set(tar.getnames())
        clip = Path(tpath).stem
        shape = json.load(tar.extractfile("__hand_shapes.json__"))
        ume = ume_from_json(shape["umetrack"])
        frames = sorted({n.split(".")[0] for n in names if n[0].isdigit()})
        for fid in frames[:: a.every]:
            if f"{fid}.hands.json" not in names or f"{fid}.image_214-1.jpg" not in names:
                continue
            cams = json.load(tar.extractfile(f"{fid}.cameras.json"))
            src = htc.from_json(cams["214-1"])
            c = (a.size - 1) / 2
            dst = htc.PinholePlaneCameraModel(width=a.size, height=a.size, f=(a.f, a.f), c=(c, c), distort_coeffs=[],
                                              T_world_from_eye=src.T_world_from_eye)
            img = np.asarray(Image.open(io.BytesIO(tar.extractfile(f"{fid}.image_214-1.jpg").read())).convert("RGB"))
            und = warp_image(src, dst, img)
            hands_j = json.load(tar.extractfile(f"{fid}.hands.json"))
            poses = decode_hand_pose(hands_j)
            T_eye_from_world = np.linalg.inv(dst.T_world_from_eye)
            gt = {}
            for side, pc in poses.items():
                vis = (hands_j.get(side.value) or {}).get("visibilities_modeled", {}).get("214-1", 0.0)
                if pc.umetrack is None or vis < a.min_vis:
                    continue
                with torch.no_grad():
                    lm, _, _ = forward_kinematics(pc.umetrack, ume, requires_mesh=False)
                lm = lm.numpy().reshape(-1, 3)
                cam = lm @ T_eye_from_world[:3, :3].T + T_eye_from_world[:3, 3]
                if (cam[:, 2] < 0.05).any():
                    continue
                uv = cam[:, :2] / cam[:, 2:] * a.f + c
                gt[side.value] = {"xyz": cam.round(5).tolist(), "uv": uv.round(2).tolist(), "vis": round(float(vis), 3)}
            if not gt:
                continue
            name = f"{clip}_{fid}"
            cv2.imwrite(str(out / f"{name}.jpg"), cv2.cvtColor(und, cv2.COLOR_RGB2BGR))
            index.append({"frame": name, "clip": clip, "K": [a.f, a.f, c, c], "hands": gt})
        tar.close()
    (out / "index.json").write_text(json.dumps(index))
    print(f"{len(index)} frames, {sum(len(r['hands']) for r in index)} hands -> {out}")


if __name__ == "__main__":
    main()
