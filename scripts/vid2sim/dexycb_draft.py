"""V2 on real data: DexYCB clips -> SkillPackage drafts, scored against DexYCB's ground truth.

Runs on the 5090 (the perception models live there). Each clip is one camera of one DexYCB
sequence (a person picks a YCB item off a table and lifts it, RGB-D at 30 fps, 640x480).

    python scripts/vid2sim/dexycb_draft.py --root ~/Workspace/roplay_v2s/data/dexycb \
        --objects 025_mug,005_tomato_soup_can --hands mediapipe --mask sam3 --out out/v2

--hands gt|mediapipe   ground-truth hand joints, or MediaPipe Hand Landmarker lifted with the depth
--mask  gt|sam3        ground-truth item mask, or SAM 3 prompted with the item's name
gt/gt isolates the draft-making geometry; mediapipe/sam3 is the full pipeline (what a phone video
gets, apart from depth). Ground truth is used only for scoring: the item's YCB mesh at its labelled
pose, and the labelled hand joints at the labelled moment of grasp.

DexYCB: CC BY-NC 4.0 (research use), https://dex-ycb.github.io
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.vid2sim.contract import check_draft  # noqa: E402
from roplay.vid2sim.extract import pad_axis_err, PALM, THUMB, TIPS, Clip, make_draft  # noqa: E402

YCB = ["002_master_chef_can", "003_cracker_box", "004_sugar_box", "005_tomato_soup_can", "006_mustard_bottle",
       "007_tuna_fish_can", "008_pudding_box", "009_gelatin_box", "010_potted_meat_can", "011_banana",
       "019_pitcher_base", "021_bleach_cleanser", "024_bowl", "025_mug", "035_power_drill", "036_wood_block",
       "037_scissors", "040_large_marker", "051_large_clamp", "052_extra_large_clamp", "061_foam_brick"]
NAMES = {"002_master_chef_can": "coffee can", "003_cracker_box": "cracker box", "004_sugar_box": "sugar box",
         "005_tomato_soup_can": "soup can", "006_mustard_bottle": "mustard bottle", "007_tuna_fish_can": "tuna can",
         "010_potted_meat_can": "meat can", "025_mug": "mug", "021_bleach_cleanser": "bleach bottle",
         "061_foam_brick": "foam brick", "036_wood_block": "wood block", "024_bowl": "bowl"}
HAND = 255
FPS = 30.0
SAM = None
USE_MESH = False  # --use-mesh
PAD_AXIS = "contacts"  # --pad-axis
STRIDE = 1  # --stride
ANTIPODAL = False  # --antipodal: a hidden fingertip goes opposite the seen one
CACHE = None  # where perception outputs are kept per clip (--cache); default <out>/cache


def intrinsics(root: Path, serial: str):
    import yaml

    class _L(yaml.SafeLoader):  # the calibration files write tuples as !!python/tuple
        pass

    _L.add_constructor("tag:yaml.org,2002:python/tuple", lambda ld, node: tuple(ld.construct_sequence(node)))
    c = yaml.load((root / "calibration" / "intrinsics" / f"{serial}_640x480.yml").read_text(), Loader=_L)["color"]
    return c["fx"], c["fy"], c["ppx"], c["ppy"]


def backproject(depth_m, mask, K):
    fx, fy, cx, cy = K
    v, u = np.nonzero(mask & (depth_m > 0.1) & (depth_m < 2.0))
    z = depth_m[v, u]
    return np.c_[(u - cx) * z / fx, (v - cy) * z / fy, z]


class Surface:
    """The YCB mesh, sampled densely, for nearest-surface queries."""

    def __init__(self, path: Path, n: int = 60000):
        import trimesh
        from scipy.spatial import cKDTree

        m = trimesh.load(path, force="mesh")
        self.pts = np.asarray(m.sample(n, seed=0) if "seed" in m.sample.__code__.co_varnames else m.sample(n))
        self.tree = cKDTree(self.pts)
        self.extent = m.bounds

    def nearest(self, p_obj):
        d, i = self.tree.query(np.atleast_2d(p_obj))
        return self.pts[i], d


def pose44(p34):
    T = np.eye(4)
    T[:3] = p34
    return T


# --- perception backends ------------------------------------------------------------------------

class Sam3Masks:
    def __init__(self):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to("cuda").eval()
        self.proc = Sam3Processor.from_pretrained("facebook/sam3")

    def __call__(self, image, text, score=0.3):  # -> (masks, scores)
        torch = self.torch
        inp = self.proc(images=image, text=text, return_tensors="pt").to("cuda")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            out = self.model(**inp)
        r = self.proc.post_process_instance_segmentation(out, threshold=score, mask_threshold=0.5,
                                                         target_sizes=inp["original_sizes"].tolist())[0]
        return [m.cpu().numpy().astype(bool) for m in r["masks"]], [float(s) for s in r["scores"]]


def track_masks(sam, images, text):
    """SAM 3 on every frame. Every instance of `text` in frame 0 is followed (most overlap with its
    last mask); the one that moves most is the item the hand picks up (a second thing of the same
    name, or a look-alike, stays where it is). Frames where it isn't found get an empty mask."""
    per = [sam(im, text)[0] for im in images]
    if not per[0]:
        return [np.zeros(images[0].size[::-1], bool) for _ in images]
    tracks = []
    for m0 in per[0]:
        tr, prev = [m0], m0
        for masks in per[1:]:
            iou = [(m & prev).sum() / max(1, (m | prev).sum()) for m in masks]
            k = int(np.argmax(iou)) if iou else -1
            if k < 0 or iou[k] < 0.2:
                tr.append(np.zeros_like(prev))
                continue
            tr.append(masks[k])
            prev = masks[k]
        tracks.append(tr)

    def travel(tr):
        cs = [np.argwhere(m).mean(0) for m in tr if m.any()]
        return float(np.linalg.norm(cs[-1] - cs[0])) if len(cs) > 1 else 0.0

    def still_at_start(tr, n=8, px=6.0):  # a pick starts from rest (another item may already be in a hand)
        cs = [np.argwhere(m).mean(0) for m in tr[:n] if m.any()]
        return len(cs) >= 2 and max(float(np.linalg.norm(c - cs[0])) for c in cs) < px

    resting = [tr for tr in tracks if still_at_start(tr)]
    return max(resting or tracks, key=travel)


class MediaPipeHands:
    """MediaPipe Hand Landmarker (Tasks API, Apache-2.0), VIDEO mode: 2D keypoints + metric relative 3D."""

    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                            running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                            min_hand_detection_confidence=0.3, min_tracking_confidence=0.3)
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.t = 0

    def __call__(self, rgb):
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        self.t += 33
        res = self.lm.detect_for_video(img, self.t)
        hands = []
        for lms, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            uv = np.array([[p.x * rgb.shape[1], p.y * rgb.shape[0]] for p in lms])
            w = np.array([[p.x, p.y, p.z] for p in wl])
            hands.append((uv, w, hd[0].score))
        return hands

    def close(self):
        self.lm.close()


def umeyama_rigid(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return R, mu_d - R @ mu_s


LIFT_JOINTS = (0, 1, 2, 5, 6, 9, 10, 13, 14, 17, 18)  # palm and first knuckles: rarely hidden behind the item


def lift_hand(uv, w, depth_m, K, surface_m=0.009, inlier_m=0.012):
    """MediaPipe's metric relative hand placed in the camera frame: each joint's depth pixel (+ a
    skin-to-joint step along the ray) -> rigid fit of the relative hand, dropping outliers (joints
    hidden by the item read too close)."""
    fx, fy, cx, cy = K
    H, W = depth_m.shape
    L, S = [], []
    for j in LIFT_JOINTS:
        u, v = int(round(uv[j, 0])), int(round(uv[j, 1]))
        if not (2 <= u < W - 2 and 2 <= v < H - 2):
            continue
        patch = depth_m[v - 2:v + 3, u - 2:u + 3]
        patch = patch[patch > 0.1]
        if len(patch) < 5:
            continue
        z = float(np.median(patch))
        ray = np.array([(uv[j, 0] - cx) / fx, (uv[j, 1] - cy) / fy, 1.0])
        p = ray * z + surface_m * ray / np.linalg.norm(ray)
        L.append(p)
        S.append(w[j])
    if len(L) < 5:
        return None
    L, S = np.array(L), np.array(S)
    keep = np.ones(len(L), bool)
    for _ in range(4):
        R, t = umeyama_rigid(S[keep], L[keep])
        res = np.linalg.norm(S @ R.T + t - L, axis=1)
        new = res < max(inlier_m, np.median(res[keep]) * 2)
        if new.sum() < 5 or (new == keep).all():
            break
        keep = new
    return w @ R.T + t


# --- one clip -----------------------------------------------------------------------------------

def load_seq(seq: Path, serial: str):
    import cv2

    d = seq / serial
    n = len(list(d.glob("color_*.jpg")))
    col = [cv2.cvtColor(cv2.imread(str(d / f"color_{i:06d}.jpg")), cv2.COLOR_BGR2RGB) for i in range(n)]
    dep = [cv2.imread(str(d / f"aligned_depth_to_color_{i:06d}.png"), cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1000.0
           for i in range(n)]
    lab = [dict(np.load(d / f"labels_{i:06d}.npz")) for i in range(n)]
    return col, dep, lab


def gt_contacts(lab, gi, surf: Surface, touch_m=0.02, move_m=0.01):
    """Ground truth: the labelled hand at the labelled grasp (same rule as the draft maker), its
    thumb / finger tips moved onto the mesh, in the item's frame-0 pose (camera frame)."""
    T = len(lab)
    P = [pose44(l["pose_y"][gi]) for l in lab]
    t0 = P[0][:3, 3]
    t_move = next((t for t in range(T) if np.linalg.norm(P[t][:3, 3] - t0) > move_m
                   and all(np.linalg.norm(P[k][:3, 3] - t0) > move_m for k in range(t, min(T, t + 3)))), T - 1)
    J = [l["joint_3d"][0] for l in lab]
    ok = [bool((j != -1).all()) for j in J]

    def dists(t):
        Pi = np.linalg.inv(P[t])
        pj = J[t] @ Pi[:3, :3].T + Pi[:3, 3]
        _, dd = surf.nearest(pj)
        return pj, dd

    t_g = None
    for t in range(t_move + 1):
        if not ok[t]:
            continue
        _, dd = dists(t)
        if dd[THUMB] < touch_m and any(dd[k] < touch_m for k in TIPS):
            t_g = t
            break
    if t_g is None:
        return None
    t_c = min(t_move, t_g + int(round(0.2 * FPS)))
    while not ok[t_c]:
        t_c -= 1
    pj, dd = dists(t_c)
    fingers = [k for k in TIPS if dd[k] < touch_m] or [max((8, 12), key=lambda k: np.linalg.norm(pj[k] - pj[THUMB]))]
    th, _ = surf.nearest(pj[THUMB])
    fi, _ = surf.nearest(pj[fingers].mean(0))
    to_cam0 = lambda p: P[0][:3, :3] @ p.ravel() + P[0][:3, 3]  # noqa: E731
    return {"contact_thumb": to_cam0(th), "contact_finger": to_cam0(fi), "model_thumb": th.ravel().round(4).tolist(),
            "model_finger": fi.ravel().round(4).tolist(), "t_move": t_move, "t_grasp": t_g,
            "t_contact": t_c, "fingers": fingers, "P0": P[0]}


DAE = Path.home() / "Workspace" / "Dae"


def dae_hands(mode, paths, col):
    """The active hand's 2-D keypoints and metric relative 3-D joints per frame from Person A's backends.
    sam3dbody: SAM 3 "hand" masks -> boxes -> SAM 3D Body's hand decoder (SAM licence).
    wilor: WiLoR's own detector + MANO regressor (research only: CC-BY-NC-ND, MANO)."""
    import os

    if str(DAE / "src") not in sys.path:
        sys.path.insert(0, str(DAE / "src"))
    if mode == "sam3dbody":
        from PIL import Image
        from vid2sim.backends import hands_sam3dbody as hb

        global SAM
        if SAM is None:
            SAM = Sam3Masks()
        hand_masks = [[m for m in SAM(Image.fromarray(c), "hand", 0.4)[0] if m.any()] for c in col]
        h, _, _ = hb.run_hands(paths, FPS / STRIDE, hand_masks)
    elif mode == "wilor":
        from vid2sim.backends import hands_wilor as hw

        cfg = hw.WilorConfig(repo=str(DAE / "third_party/WiLoR"), weights_dir=str(DAE / "checkpoints/wilor"))
        cwd = os.getcwd()
        try:
            os.chdir(DAE)  # its MANO / config paths are relative to the repo
            h, _, _ = hw.run_hands(paths, FPS / STRIDE, cfg)
        finally:
            os.chdir(cwd)
    else:
        raise ValueError(mode)
    return np.asarray(h.kp2d), np.asarray(h.rel3d), np.asarray(h.valid, bool)


def run_clip(root, seq, serial, gi_name, gi, hands_mode, mask_mode, sam, mp_model, out_dir):
    from PIL import Image

    col, dep, lab = load_seq(seq, serial)
    lab_full = lab
    if STRIDE > 1:  # perception on every STRIDE-th frame (SAM 3 per frame is the slow part); GT keeps all
        col, dep, lab = col[::STRIDE], dep[::STRIDE], lab[::STRIDE]
    K = intrinsics(root, serial)
    ycb_id = YCB.index(gi_name) + 1
    label = NAMES.get(gi_name, gi_name.split("_", 1)[1].replace("_", " "))
    T = len(col)
    t_start = time.time()
    cdir = Path(CACHE or out_dir / "cache")
    sfx = f"_s{STRIDE}" if STRIDE > 1 else ""
    mask_cache = cdir / f"{seq.name}_{serial}_mask-{mask_mode}{sfx}.npz"
    hand_cache = cdir / f"{seq.name}_{serial}_hands-{hands_mode}{sfx}.npz"
    legacy = cdir / f"{seq.name}_{serial}_{hands_mode}_{mask_mode}{sfx}.npz"  # first runs kept both in one file
    legacy_masks = cdir / f"{seq.name}_{serial}_mediapipe_{mask_mode}{sfx}.npz"
    unpack = lambda a: list(np.unpackbits(a, axis=-1)[..., :640].astype(bool))  # noqa: E731
    row_cached = True
    if mask_mode == "gt":
        masks = [l["seg"] == ycb_id for l in lab]
    elif mask_cache.exists():
        masks = unpack(np.load(mask_cache)["masks"])
    elif legacy_masks.exists():
        masks = unpack(np.load(legacy_masks)["masks"])
    else:
        row_cached = False
        global SAM
        if SAM is None:
            SAM = Sam3Masks()  # loaded on the first clip that isn't cached
        masks = track_masks(SAM, [Image.fromarray(c) for c in col], label)
        cdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(mask_cache, masks=np.packbits(np.array(masks), axis=-1))
    if hands_mode == "gt":
        hand = np.array([l["joint_3d"][0] if (l["joint_3d"] != -1).all() else np.full((21, 3), np.nan) for l in lab])
    elif hand_cache.exists():
        hand = np.load(hand_cache)["hand"]
    elif legacy.exists():
        hand = np.load(legacy)["hand"]
    else:
        row_cached = False
        if hands_mode == "mediapipe":
            mp = MediaPipeHands(mp_model)
            hand = np.full((T, 21, 3), np.nan)
            for t in range(T):
                hs = mp(col[t])
                if not hs:
                    continue
                # the hand nearest the item (DexYCB: one hand in view; a phone video may show two)
                m = masks[t] if masks[t].any() else masks[0]
                vy, vx = np.nonzero(m) if m.any() else (np.array([240]), np.array([320]))
                cc = np.array([vx.mean(), vy.mean()])
                uv, w, _ = min(hs, key=lambda h: np.linalg.norm(h[0].mean(0) - cc))
                j = lift_hand(uv, w, dep[t], K)
                if j is not None:
                    hand[t] = j
            mp.close()
        else:  # Person A's backends (read-only use): SAM 3D Body's hand decoder, or WiLoR
            paths = [seq / serial / f"color_{i:06d}.jpg" for i in range(0, len(lab_full), STRIDE)][:T]
            uvs, rels, valid = dae_hands(hands_mode, paths, col)
            hand = np.full((T, 21, 3), np.nan)
            for t in range(T):
                if valid[t]:
                    j = lift_hand(uvs[t], rels[t], dep[t], K)
                    if j is not None:
                        hand[t] = j
        cdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(hand_cache, hand=hand)
    hand_seg = [l["seg"] == HAND for l in lab] if mask_mode == "gt" else [np.zeros_like(m) for m in masks]
    import cv2

    # masks eroded 2 px: depth at an item's outline is a mix of the item and what's behind it
    er = lambda m: cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)  # noqa: E731
    obj_pts = [backproject(dep[t], er(masks[t] & ~hand_seg[t]), K) for t in range(T)]
    # table: depth outside item and hand, within 40 cm of the item (frame 0)
    o0 = obj_pts[0]
    if len(o0) < 50:
        return {"error": "item not seen in frame 0"}
    allp = backproject(dep[0], ~masks[0] & ~hand_seg[0], K)
    near = allp[np.linalg.norm(allp - o0.mean(0), axis=1) < 0.40]
    rng = np.random.default_rng(0)
    near = near[rng.choice(len(near), min(len(near), 20000), replace=False)]
    surf = Surface(root / "models" / gi_name / "textured_simple.obj")
    P0 = pose44(lab[0]["pose_y"][gi])
    clip = Clip(label=label, fps=FPS / STRIDE, hand=hand, obj_pts=obj_pts, table_pts=near,
                video_uri=f"dexycb://{seq.parent.name}/{seq.name}/{serial}", depth_mode="rgbd",
                # --use-mesh: the item's model at its labelled pose (the stand-in for mesh + FoundationPose)
                item_surface=(surf.pts[::4] @ P0[:3, :3].T + P0[:3, 3]) if USE_MESH else None,
                mesh_uri=f"ycb://{gi_name}" if USE_MESH else "")
    draft = make_draft(clip, antipodal=ANTIPODAL, pad_axis=PAD_AXIS)
    wall = time.time() - t_start
    gt = gt_contacts(lab_full, gi, surf)
    row = {"seq": seq.name, "serial": serial, "item": gi_name, "label": label, "hands": hands_mode, "mask": mask_mode,
           "hand_seen": float((~np.isnan(hand).any(axis=(1, 2))).mean()), "wall_s": round(wall, 1), "cached": row_cached,
           "contract": check_draft(draft.skill), "evidence": {k: v for k, v in draft.evidence.items() if k != "wrist_path_obj"},
           "primitive": draft.skill.object_abstraction.primitive_type, "symmetry": draft.skill.object_abstraction.symmetry,
           "dims": draft.skill.object_abstraction.dimensions_m}
    kc = draft.keypoints_cam()
    # the hand tracker's own error: fingertips vs the labelled joints, over the frames both have
    gtj = np.array([l["joint_3d"][0] if (l["joint_3d"] != -1).all() else np.full((21, 3), np.nan) for l in lab])
    tip_err = np.linalg.norm(hand[:, [THUMB, 8, 12]] - gtj[:, [THUMB, 8, 12]], axis=2)
    if np.isfinite(tip_err).any():
        row["hand_tip_err_m"] = round(float(np.nanmedian(tip_err)), 4)
    P0i = None
    if gt is not None:
        P0i = np.linalg.inv(gt["P0"])
        row["gt"] = {k: gt[k] for k in ("t_move", "t_grasp", "t_contact", "fingers", "model_thumb", "model_finger")}
        row["err_m"] = {k: round(float(np.linalg.norm(kc[k] - gt[k])), 4) for k in ("contact_thumb", "contact_finger")}
        row["pad_axis_err_deg"] = pad_axis_err(draft, gt["contact_thumb"], gt["contact_finger"])
        row["gt_width_m"] = round(float(np.linalg.norm(gt["contact_thumb"] - gt["contact_finger"])), 4)
        # which part the hand took (GT): distance from the mesh's vertical axis vs the body radius
    # on the item: each keypoint's distance to the mesh surface at its frame-0 pose
    if P0i is None:
        P0i = np.linalg.inv(pose44(lab[0]["pose_y"][gi]))
    # how the item rests: angle between its model z axis and the table's up (YCB models: z = up when standing)
    up = draft.to_cam[:3, 2]
    row["gt_tilt_deg"] = round(math.degrees(math.acos(abs(float(np.linalg.inv(P0i)[:3, 2] @ up)))), 1)
    row["off_surface_m"] = {k: round(float(surf.nearest(P0i[:3, :3] @ v + P0i[:3, 3])[1][0]), 4) for k, v in kc.items()}
    sid = f"{draft.skill.skill_id}__{seq.name}_{serial}_{hands_mode}_{mask_mode}"
    (out_dir / "drafts").mkdir(parents=True, exist_ok=True)
    (out_dir / "drafts" / f"{sid}.json").write_text(draft.skill.model_dump_json(indent=1))
    (out_dir / "drafts" / f"{sid}.evidence.json").write_text(json.dumps(
        {**draft.evidence, "to_cam": draft.to_cam.tolist(), "gt": {k: (v.tolist() if hasattr(v, "tolist") else v)
                                                                 for k, v in (gt or {}).items()}}, default=float))
    row["draft"] = sid
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path.home() / "Workspace/roplay_v2s/data/dexycb"))
    ap.add_argument("--subjects", default="20200709-subject-01")
    ap.add_argument("--objects", default="025_mug,005_tomato_soup_can,002_master_chef_can")
    ap.add_argument("--cams", default="all")
    ap.add_argument("--seqs", default="", help="only these sequence names (comma-separated)")
    ap.add_argument("--hands", default="gt", choices=("gt", "mediapipe", "sam3dbody", "wilor"))
    ap.add_argument("--mask", default="gt", choices=("gt", "sam3"))
    ap.add_argument("--mp-model", default=str(Path.home() / "Workspace/Dae/checkpoints/hand_landmarker.task"))
    ap.add_argument("--max-seqs", type=int, default=99)
    ap.add_argument("--out", default="out/v2")
    ap.add_argument("--pad-axis", default="contacts", choices=("contacts", "mcp"))
    ap.add_argument("--use-mesh", action="store_true", help="the item's model at its labelled pose for contacts / pads")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th frame (30 fps / n)")
    ap.add_argument("--antipodal", action="store_true", help="a fingertip the camera can't see goes opposite the seen one")
    ap.add_argument("--cache", default="", help="perception cache dir shared between runs (default <out>/cache)")
    a = ap.parse_args()
    global CACHE, ANTIPODAL, STRIDE, PAD_AXIS, USE_MESH
    CACHE, ANTIPODAL, STRIDE, PAD_AXIS, USE_MESH = a.cache or None, a.antipodal, a.stride, a.pad_axis, a.use_mesh
    import yaml

    root, out = Path(a.root).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    want = a.objects.split(",")
    sam = None
    rows_path = out / (f"rows_{a.hands}_{a.mask}{'_antipodal' if a.antipodal else ''}{f'_s{a.stride}' if a.stride > 1 else ''}"
                       f"{'_mcp' if a.pad_axis == 'mcp' else ''}{'_mesh' if a.use_mesh else ''}.jsonl")
    done = set()
    if rows_path.exists():
        done = {(r["seq"], r["serial"]) for r in map(json.loads, rows_path.read_text().splitlines()) if "seq" in r}
    n_seq = {}
    for subj in a.subjects.split(","):
        for seq in sorted((root / subj).iterdir()):
            meta = yaml.safe_load((seq / "meta.yml").read_text())
            gi_name = YCB[meta["ycb_ids"][meta["ycb_grasp_ind"]] - 1]
            if a.seqs and seq.name not in a.seqs.split(","):
                continue
            if gi_name not in want or n_seq.get(gi_name, 0) >= a.max_seqs:
                continue
            n_seq[gi_name] = n_seq.get(gi_name, 0) + 1
            serials = meta["serials"] if a.cams == "all" else a.cams.split(",")
            for serial in serials:
                if (seq.name, serial) in done:
                    continue
                try:
                    row = run_clip(root, seq, serial, gi_name, meta["ycb_grasp_ind"], a.hands, a.mask, sam, a.mp_model, out)
                except Exception as e:  # noqa: BLE001 -- a clip that crashes is a failure with its reason
                    import traceback

                    row = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-600:]}
                row.update(seq=seq.name, serial=serial, item=gi_name)
                with rows_path.open("a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                e = row.get("err_m", {})
                print(f"{seq.name} {serial} {gi_name:22s} thumb {e.get('contact_thumb', float('nan')) * 100:5.1f} cm  "
                      f"finger {e.get('contact_finger', float('nan')) * 100:5.1f} cm  {row.get('primitive', '')} "
                      f"{row.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
