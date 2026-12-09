"""DexYCB (NVlabs, CVPR 2021; https://dex-ycb.github.io; CC BY-NC 4.0, direct download, no registration).

A person picks one of several YCB items off a table; 8 fixed RealSense D415 RGB-D cameras (640 x 480). Not
egocentric, but it has what HOT3D lacks: a real depth camera (so the same fit can run on measured depth, table
included) and the classic YCB cans, boxes, mug and bottle. Per frame `labels_*.npz`: `seg` (item id per pixel,
255 = hand), `pose_y` (item poses in that camera's frame). Models: `models/<name>/textured_simple.obj`, metres.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from asset_datasets import common as C

YCB = {1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box", 4: "005_tomato_soup_can", 5: "006_mustard_bottle",
       6: "007_tuna_fish_can", 7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can", 10: "011_banana",
       11: "019_pitcher_base", 12: "021_bleach_cleanser", 13: "024_bowl", 14: "025_mug", 15: "035_power_drill",
       16: "036_wood_block", 17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp", 20: "052_extra_large_clamp",
       21: "061_foam_brick"}
FRAME_FRACTIONS = (0.0, 0.75)  # the first frame (everything at rest, no hand) and one late in the lift (item in the hand)
MOVE_WINDOW = 10  # frames (1/3 s) over which an item's motion is measured
MOVING_M = 0.005  # moved more than 5 mm in that window: it is being handled, not resting
DEPTH_UNIT_M = 0.001  # the aligned depth PNGs are in millimetres


def _yaml(path: Path) -> dict:
    import yaml

    class Loader(yaml.SafeLoader):  # the files write tuples as !!python/tuple
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda ld, node: tuple(ld.construct_sequence(node)))
    return yaml.load(path.read_text(), Loader=Loader)


def _pose44(p34: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3] = p34
    return T


CLIP_FRAME_COUNT = 10  # frames taken evenly from each clip (2-3 s) for the per-clip estimate
HAND_LABEL = 255  # the hand's value in `seg`


def prep_clips(root: Path, out: Path, max_clips: int | None = None) -> list[dict]:
    """Every item in CLIP_FRAME_COUNT frames of every clip (one camera per clip, a different one each clip): rows
    carry `clip`, and the labelled hand joints (camera frame + pixels) for the hand-size scale anchor; the frame
    folder gets `hand.png` (the dataset's hand mask)."""
    import cv2

    seqs = sorted(p.parent for p in root.glob("*-subject-*/*/meta.yml"))[:max_clips]
    meshes: dict[str, object] = {}
    rows: list[dict] = []
    for si, seq in enumerate(seqs):
        meta = _yaml(seq / "meta.yml")
        serial = meta["serials"][si % len(meta["serials"])]
        intr = _yaml(root / "calibration" / "intrinsics" / f"{serial}_640x480.yml")["color"]
        K = (intr["fx"], intr["fy"], intr["ppx"], intr["ppy"])
        d = seq / serial
        clip = f"{seq.parent.name}_{seq.name}_{serial}"
        for i in np.linspace(0, meta["num_frames"] - 1, CLIP_FRAME_COUNT).round().astype(int):
            lab = np.load(d / f"labels_{i:06d}.npz")
            prev = np.load(d / f"labels_{max(0, i - MOVE_WINDOW):06d}.npz")
            rgb = cv2.cvtColor(cv2.imread(str(d / f"color_{i:06d}.jpg")), cv2.COLOR_BGR2RGB)
            sensor = cv2.imread(str(d / f"aligned_depth_to_color_{i:06d}.png"), cv2.IMREAD_ANYDEPTH).astype(np.float32) * DEPTH_UNIT_M
            h, w = sensor.shape
            meshes_cam, modal, poses, moving = {}, {}, {}, {}
            for gi, yid in enumerate(meta["ycb_ids"]):
                key = str(yid)
                if not np.any(lab["pose_y"][gi]):
                    continue
                if key not in meshes:
                    meshes[key] = C.load_mesh_m(str(root / "models" / YCB[yid] / "textured_simple.obj"))
                T = _pose44(lab["pose_y"][gi])
                m = meshes[key].copy()
                m.apply_transform(T)
                meshes_cam[key], poses[key] = m, T
                modal[key] = lab["seg"] == yid
                moving[key] = bool(np.linalg.norm(lab["pose_y"][gi][:, 3] - prev["pose_y"][gi][:, 3]) > MOVING_M)
            if not meshes_cam:
                continue
            depth, items = C.frame_items(meshes_cam, modal, K, w, h)
            keep = [k for k, it in items.items() if C.usable_in_clip(it)]
            if not keep:
                continue
            frame_id = f"{clip}_{i:06d}"
            fdir = out / "frames" / "dexycb" / frame_id
            C.write_frame(fdir, rgb, K, "dexycb", f"{seq.parent.name}/{seq.name}/{serial}:{i}", depth, sensor)
            cv2.imwrite(str(fdir / "hand.png"), (lab["seg"] == HAND_LABEL).astype(np.uint8) * 255)
            for k, it in items.items():
                C.write_mask(fdir, k, it["mask"])
            j3, j2 = lab["joint_3d"][0], lab["joint_2d"][0]
            hand = None if (j3 == -1).all() else {"joint_3d": j3.round(5).tolist(), "joint_2d": j2.round(2).tolist()}
            for k in keep:
                row = C.sample_row("dexycb", frame_id, k, YCB[int(k)], str(root / "models" / YCB[int(k)] / "textured_simple.obj"),
                                   poses[k], items[k], moving[k], [o for o in items if o != k])
                row.update({"clip": clip, "frame_index": int(i), "hand": hand})
                rows.append(row)
        print(clip, len(rows), flush=True)
    return rows


def prep(root: Path, out: Path, max_clips: int | None = None) -> list[dict]:
    import cv2

    seqs = sorted(p.parent for p in root.glob("*-subject-*/*/meta.yml"))[:max_clips]
    meshes: dict[str, object] = {}
    rows: list[dict] = []
    per_obj: dict[str, int] = {}
    for frac in FRAME_FRACTIONS:
        for si, seq in enumerate(seqs):
            meta = _yaml(seq / "meta.yml")
            serial = meta["serials"][si % len(meta["serials"])]  # one camera per clip, a different one each clip
            intr = _yaml(root / "calibration" / "intrinsics" / f"{serial}_640x480.yml")["color"]
            K = (intr["fx"], intr["fy"], intr["ppx"], intr["ppy"])
            i = int(round(frac * (meta["num_frames"] - 1)))
            d = seq / serial
            lab = np.load(d / f"labels_{i:06d}.npz")
            prev = np.load(d / f"labels_{max(0, i - MOVE_WINDOW):06d}.npz")
            rgb = cv2.cvtColor(cv2.imread(str(d / f"color_{i:06d}.jpg")), cv2.COLOR_BGR2RGB)
            sensor = cv2.imread(str(d / f"aligned_depth_to_color_{i:06d}.png"), cv2.IMREAD_ANYDEPTH).astype(np.float32) * DEPTH_UNIT_M
            h, w = sensor.shape
            meshes_cam, modal, poses, moving = {}, {}, {}, {}
            for gi, yid in enumerate(meta["ycb_ids"]):
                key = str(yid)
                if not np.any(lab["pose_y"][gi]):  # an all-zero pose = not tracked in this frame
                    continue
                if key not in meshes:
                    meshes[key] = C.load_mesh_m(str(root / "models" / YCB[yid] / "textured_simple.obj"))
                T = _pose44(lab["pose_y"][gi])
                m = meshes[key].copy()
                m.apply_transform(T)
                meshes_cam[key], poses[key] = m, T
                modal[key] = lab["seg"] == yid
                moving[key] = bool(np.linalg.norm(lab["pose_y"][gi][:, 3] - prev["pose_y"][gi][:, 3]) > MOVING_M)
            if not meshes_cam:
                continue
            depth, items = C.frame_items(meshes_cam, modal, K, w, h)
            keep = [k for k, it in items.items() if C.usable(it) and per_obj.get(k, 0) < C.MAX_SAMPLES_PER_OBJECT]
            if not keep:
                continue
            frame_id = f"{seq.parent.name}_{seq.name}_{serial}_{i:06d}"
            fdir = out / "frames" / "dexycb" / frame_id
            C.write_frame(fdir, rgb, K, "dexycb", f"{seq.parent.name}/{seq.name}/{serial}:{i}", depth, sensor)
            for k, it in items.items():
                C.write_mask(fdir, k, it["mask"])
            for k in keep:
                per_obj[k] = per_obj.get(k, 0) + 1
                rows.append(C.sample_row("dexycb", frame_id, k, YCB[int(k)], str(root / "models" / YCB[int(k)] / "textured_simple.obj"),
                                         poses[k], items[k], moving[k], [o for o in items if o != k]))
            print(frame_id, [f"{YCB[int(k)]}:{items[k]['visible_fraction']:.2f}" for k in keep], flush=True)
    return rows
