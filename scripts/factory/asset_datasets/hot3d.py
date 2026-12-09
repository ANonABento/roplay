"""HOT3D-Clips (Meta), Aria glasses clips, from the ungated BOP mirror `bop-benchmark/hot3d` on Hugging Face.

Licence (hot3d_dataset_license_agreement.pdf in the mirror): sequences CC BY-SA 4.0, object models CC BY-SA 4.0
with a no-sale clause, hand annotations CC BY-NC-SA 4.0. Research use.

Per clip tar: per frame `<fid>.image_214-1.jpg` (the RGB fisheye, 1408 x 1408, mounted on its side),
`<fid>.cameras.json` (FISHEYE624 calibration + pose), `<fid>.objects.json` (pose, amodal and modal masks per
stream). The fisheye image is warped to an upright pinhole camera; the truth depth is ray-cast from the object
models at their poses (Aria has no depth sensor). No hand-tracking toolkit is needed: the FISHEYE624 projection
is written out below and checked against the dataset's own amodal masks (`mask_iou` in each sample row).
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from asset_datasets import common as C

STREAM = "214-1"  # Aria's RGB camera
PIN_SIZE = 1024  # the upright pinhole image, px
PIN_FOCAL = 500.0  # ~91 deg field of view; Aria's fisheye has ~610 px focal at its centre, so little is lost
FRAMES_PER_CLIP = (15, 75, 135)  # early, middle, late of each 150-frame (5 s) clip
MOVE_WINDOW = 10  # frames (1/3 s) over which an item's motion is measured
MOVING_M = 0.005  # moved more than 5 mm in that window: it is being handled, not resting
# the raw image is rotated 90 deg counter-clockwise: upright x (right) = raw -y, upright y (down) = raw +x
R_RAW_FROM_UPRIGHT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def quat_trans(j: dict) -> np.ndarray:
    w, x, y, z = j["quaternion_wxyz"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, j["translation_xyz"]
    return T


def fisheye624_project(p: np.ndarray, params) -> np.ndarray:
    """Project camera-frame points (N x 3, z > 0) with Aria's FISHEYE624 model: params = f, cx, cy, 6 radial,
    2 tangential, 4 thin-prism."""
    f, cx, cy = params[:3]
    k, (p0, p1), s = params[3:9], params[9:11], params[11:15]
    a, b = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    r = np.hypot(a, b)
    th = np.arctan(r)
    th2 = th * th
    poly = np.ones_like(th)
    term = np.ones_like(th)
    for ki in k:
        term = term * th2
        poly = poly + ki * term
    scale = np.where(r > 1e-9, th * poly / np.maximum(r, 1e-9), 1.0)
    x, y = a * scale, b * scale
    r2 = x * x + y * y
    tang = 2 * (x * p0 + y * p1)
    xd = x * (1 + tang) + r2 * p0 + s[0] * r2 + s[1] * r2 * r2
    yd = y * (1 + tang) + r2 * p1 + s[2] * r2 + s[3] * r2 * r2
    return np.c_[f * xd + cx, f * yd + cy]


def decode_rle(m: dict) -> np.ndarray:
    out = np.zeros(m["height"] * m["width"], dtype=bool)
    rle = m["rle"]
    for start, length in zip(rle[0::2], rle[1::2]):
        out[start:start + length] = True
    return out.reshape(m["height"], m["width"])


class Warp:
    """Fisheye image -> upright pinhole image, as a cv2.remap lookup."""

    def __init__(self, cam: dict):
        c = (PIN_SIZE - 1) / 2
        self.K = (PIN_FOCAL, PIN_FOCAL, c, c)
        u, v = np.meshgrid(np.arange(PIN_SIZE, dtype=np.float64), np.arange(PIN_SIZE, dtype=np.float64))
        rays = np.stack([(u - c) / PIN_FOCAL, (v - c) / PIN_FOCAL, np.ones_like(u)], axis=-1).reshape(-1, 3)
        uv = fisheye624_project(rays @ R_RAW_FROM_UPRIGHT.T, cam["calibration"]["projection_params"])
        self.map_x = uv[:, 0].reshape(PIN_SIZE, PIN_SIZE).astype(np.float32)
        self.map_y = uv[:, 1].reshape(PIN_SIZE, PIN_SIZE).astype(np.float32)
        T = np.eye(4)
        T[:3, :3] = R_RAW_FROM_UPRIGHT
        self.T_world_from_cam = quat_trans(cam["T_world_from_camera"]) @ T

    def __call__(self, img: np.ndarray, nearest: bool = False) -> np.ndarray:
        import cv2

        return cv2.remap(img, self.map_x, self.map_y, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def prep(root: Path, out: Path, max_clips: int | None = None) -> list[dict]:
    """Write frames and sample rows for every usable (frame, item) of the downloaded Aria clips."""
    from PIL import Image

    models = root / "object_models"
    meshes: dict[str, object] = {}
    rows: list[dict] = []
    per_obj: dict[str, int] = {}
    tars = sorted((root / "train_aria").glob("clip-*.tar"))[:max_clips]
    # round-robin over the chosen frame slots so the per-item cap fills from many clips, not the first few
    for slot in FRAMES_PER_CLIP:
        for tpath in tars:
            with tarfile.open(tpath) as tar:
                names = set(tar.getnames())
                fids = sorted({n.split(".")[0] for n in names if n[0].isdigit()})
                if slot >= len(fids) or f"{fids[slot]}.image_{STREAM}.jpg" not in names:
                    continue
                fid = fids[slot]
                cams = json.load(tar.extractfile(f"{fid}.cameras.json"))
                if STREAM not in cams:
                    continue
                objs = json.load(tar.extractfile(f"{fid}.objects.json"))
                prev = json.load(tar.extractfile(f"{fids[max(0, slot - MOVE_WINDOW)]}.objects.json"))
                img = np.asarray(Image.open(io.BytesIO(tar.extractfile(f"{fid}.image_{STREAM}.jpg").read())).convert("RGB"))
            warp = Warp(cams[STREAM])
            T_cam_from_world = np.linalg.inv(warp.T_world_from_cam)
            meshes_cam, modal, amodal_ds, poses, info = {}, {}, {}, {}, {}
            for oid, inst in objs.items():
                o = inst[0]
                if oid not in meshes:
                    meshes[oid] = C.load_mesh_m(str(models / f"obj_{int(oid):06d}.glb"))
                T = T_cam_from_world @ quat_trans(o["T_world_from_object"])
                m = meshes[oid].copy()
                m.apply_transform(T)
                meshes_cam[oid], poses[oid] = m, T
                if STREAM in o.get("masks_modal", {}):
                    modal[oid] = warp(decode_rle(o["masks_modal"][STREAM]).astype(np.uint8), nearest=True) > 0
                if STREAM in o.get("masks_amodal", {}):
                    amodal_ds[oid] = warp(decode_rle(o["masks_amodal"][STREAM]).astype(np.uint8), nearest=True) > 0
                moved = np.linalg.norm(np.array(o["T_world_from_object"]["translation_xyz"])
                                       - np.array(prev[oid][0]["T_world_from_object"]["translation_xyz"])) if oid in prev else 0.0
                info[oid] = (o["object_name"], bool(moved > MOVING_M))
            depth, items = C.frame_items(meshes_cam, modal, warp.K, PIN_SIZE, PIN_SIZE)
            frame_id = f"{tpath.stem}_{fid}"
            keep = [k for k, it in items.items() if C.usable(it) and per_obj.get(k, 0) < C.MAX_SAMPLES_PER_OBJECT]
            if not keep:
                continue
            fdir = out / "frames" / "hot3d" / frame_id
            C.write_frame(fdir, warp(img), warp.K, "hot3d", f"{tpath.name}:{fid}", depth)
            for k, it in items.items():  # every item's mask is written: the others are kept out of the table ring
                C.write_mask(fdir, k, it["mask"])
            for k in keep:
                per_obj[k] = per_obj.get(k, 0) + 1
                row = C.sample_row("hot3d", frame_id, k, info[k][0], str(models / f"obj_{int(k):06d}.glb"), poses[k], items[k],
                                   info[k][1], [o for o in items if o != k])
                if k in amodal_ds:  # check of this file's camera model: our render of the item alone vs the dataset's
                    alone = C.render_ids({k: meshes_cam[k]}, warp.K, PIN_SIZE, PIN_SIZE)[0] > 0
                    row["mask_iou"] = round(float((alone & amodal_ds[k]).sum() / max(1, (alone | amodal_ds[k]).sum())), 4)
                rows.append(row)
            print(frame_id, [f"{info[k][0]}:{items[k]['visible_fraction']:.2f}" for k in keep], flush=True)
    return rows
