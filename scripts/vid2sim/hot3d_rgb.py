"""The colour-only path (Ray-Ban Meta stand-in) on the same HOT3D clips as hot3d_draft.py.

Ray-Ban Meta Gen 2: one ultra-wide camera, no hand tracking, no depth. Here, per clip, the headset's
left camera (stream 1201-1 on Quest 3 clips; it is monochrome there, so this is pessimistic for a colour
camera) is warped to a ~95 deg pinhole and then only images are used:
  - the item: SAM 3 prompted with its name, the instance that moves;
  - depth: MoGe-2 (MIT) per frame, scaled once per clip so the item's seen extent matches its known
    size (the size prior a label + SAM 3D Objects would give; here the object model's largest side);
  - the hand: SAM 3D Body's hand decoder on SAM 3 "hand" boxes, placed with the scaled depth.
Camera motion: the headset moves, so each frame goes to the world with the dataset's camera pose (the
stand-in for ViPE's camera track, which this doesn't test). Then the same draft maker, and the same
scoring, as the Quest stand-in.

Two steps, two interpreters:
    prep (needs hand_tracking_toolkit):   python hot3d_rgb.py prep out/hot3d/rows_noise0.000.jsonl data/hot3d/quest3 out/hot3d_rgb
    run  (needs Person A's Dae env):      python hot3d_rgb.py run out/hot3d_rgb --models data/hot3d/models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
STREAM, SIZE, F = "1201-1", 800, 380.0
STRIDE = 3
ROLL_DEG = -90.0
JOINT_FIT = False  # --joint-fit
VLM: dict = {}  # --vlm labels.jsonl: clip -> its first take (vlm_label.py)
ROWS = "rows_rgb.jsonl"


def touch_fit(j, uv, item_cam, mask, touch_m=0.012, margin_px=30):
    """Hand and item fitted together: when the fingertips are on the item in the image, slide the
    whole hand along the camera rays (a scale about the camera keeps its 2-D keypoints) until the
    nearest fingertip is touch_m from the item's points. Monocular depth is unreliable at the
    fingers (they sit in front of the item); the item's surface is the better reference."""
    if len(item_cam) < 30 or not mask.any():
        return j
    ys, xs = np.nonzero(mask)
    lo, hi = np.array([xs.min(), ys.min()]) - margin_px, np.array([xs.max(), ys.max()]) + margin_px
    tips = uv[[4, 8, 12]]
    if not ((tips >= lo) & (tips <= hi)).all(axis=1).any():
        return j
    from scipy.spatial import cKDTree

    tree = cKDTree(item_cam[:: max(1, len(item_cam) // 4000)])
    best, best_s = None, 1.0
    for sc in np.linspace(0.5, 1.8, 131):
        dmin = float(tree.query(j[[4, 8, 12]] * sc)[0].min())
        err = abs(dmin - touch_m)
        if best is None or err < best:
            best, best_s = err, sc
    return j * best_s


def prep(rows_path: str, clips_dir: str, out_dir: str):
    import io
    import tarfile

    import cv2
    from PIL import Image
    from hand_tracking_toolkit import camera as htc
    from hand_tracking_toolkit.dataset import warp_image

    from hot3d_draft import T, load_clip

    out = Path(out_dir)
    rows = [json.loads(line) for line in open(rows_path)]
    for r in rows:
        if "skill" not in r:
            continue
        clip = r["clip"]
        tar = tarfile.open(Path(clips_dir) / f"{clip}.tar")
        objs, hands, _ = load_clip(Path(clips_dir) / f"{clip}.tar")
        names = sorted({n.split(".")[0] for n in tar.getnames() if n[0].isdigit()})
        d = out / clip
        d.mkdir(parents=True, exist_ok=True)
        c = (SIZE - 1) / 2
        Tc, Pobj, Hgt = [], [], []
        for i, fid in enumerate(names):
            if i % STRIDE:
                continue
            cams = json.load(tar.extractfile(f"{fid}.cameras.json"))
            src = htc.from_json(cams[STREAM])
            Rz = np.eye(4)  # the Quest's cameras are mounted on their side: turn the pinhole upright
            a = np.radians(ROLL_DEG)
            Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            dst = htc.PinholePlaneCameraModel(width=SIZE, height=SIZE, f=(F, F), c=(c, c), distort_coeffs=[],
                                              T_world_from_eye=np.asarray(src.T_world_from_eye) @ Rz)
            img = np.asarray(Image.open(io.BytesIO(tar.extractfile(f"{fid}.image_{STREAM}.jpg").read())).convert("RGB"))
            cv2.imwrite(str(d / f"{len(Tc):04d}.jpg"), cv2.cvtColor(warp_image(src, dst, img), cv2.COLOR_RGB2BGR))
            Tc.append(np.asarray(dst.T_world_from_eye))
            Pobj.append(objs[i][r["obj"]])
            Hgt.append(hands[i].get(r["side"], np.full((21, 3), np.nan)))
        np.savez(d / "meta.npz", K=np.array([F, F, c, c]), T_world_from_cam=np.array(Tc), obj_pose=np.array(Pobj),
                 hand_gt=np.array(Hgt), fps=30.0 / STRIDE)
        (d / "info.json").write_text(json.dumps({"clip": clip, "obj": r["obj"], "item": r["item"], "side": r["side"]}))
        tar.close()
        print("prepped", clip, len(Tc))


def run(out_dir: str, models: str):
    import os

    import cv2
    from PIL import Image

    from dexycb_draft import DAE, Sam3Masks, backproject, lift_hand, track_masks
    from hot3d_draft import Mesh
    from roplay.vid2sim.contract import check_draft
    from roplay.vid2sim.extract import THUMB, TIPS, Clip, make_draft, pad_axis_err

    sys.path.insert(0, str(DAE / "src"))
    from vid2sim.backends import depth_moge as dm
    from vid2sim.backends import hands_sam3dbody as hb

    class LazySam:  # SAM 3 loads only when a clip isn't cached
        m = None

        def __call__(self, *a, **k):
            if self.m is None:
                self.m = Sam3Masks()
            return self.m(*a, **k)

    sam = LazySam()
    out = Path(out_dir)
    rows_path = out / ROWS
    done = {json.loads(line)["clip"] for line in open(rows_path)} if rows_path.exists() else set()
    for d in sorted(p for p in out.iterdir() if (p / "meta.npz").exists()):
        info = json.loads((d / "info.json").read_text())
        if info["clip"] in done:
            continue
        try:
            row = run_clip(d, info, models, sam, dm, hb, DAE, backproject, lift_hand, track_masks, Mesh, Clip,
                           make_draft, check_draft, pad_axis_err, THUMB, TIPS, os, cv2, Image)
        except Exception as e:  # noqa: BLE001
            import traceback

            row = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-600:]}
        row["clip"] = info["clip"]
        with rows_path.open("a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print(info["clip"], info["item"], row.get("err_m"), row.get("error", ""), flush=True)


def run_clip(d, info, models, sam, dm, hb, DAE, backproject, lift_hand, track_masks, Mesh, Clip, make_draft,
             check_draft, pad_axis_err, THUMB, TIPS, os, cv2, Image):
    meta = np.load(d / "meta.npz")
    K, Tw, P, Hgt = meta["K"], meta["T_world_from_cam"], meta["obj_pose"], meta["hand_gt"]
    paths = sorted(p.resolve() for p in d.glob("*.jpg"))
    col = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
    n = len(col)
    label = info["item"]
    cache = d / ("percep_vlm.npz" if VLM.get(info["clip"]) else "percep.npz")
    if cache.exists():  # perception already ran on this clip
        c = np.load(cache)
        masks = list(np.unpackbits(c["masks"], axis=-1)[..., :SIZE].astype(bool))
        depth, uvs, rels, valid, s = c["depth"].astype(np.float32), c["uvs"], c["rels"], c["valid"], float(c["scale"])
        mesh = Mesh(Path(models) / f"obj_{int(info['obj']):06d}.glb")
    else:
        ims = [Image.fromarray(c) for c in col]
        masks = [np.zeros(col[0].shape[:2], bool)]
        prompts = [label, label.split()[-1], label.split()[0]]  # "potato masher", "masher", "potato"
        if VLM.get(info["clip"]):  # Ray-Ban mode: the video model names the item; no dataset label
            t = VLM[info["clip"]]
            prompts = list(t.get("sam3_prompts") or []) + ([t["item"]] if t.get("item") else [])
        for prompt in dict.fromkeys(prompts):
            masks = track_masks(lambda im, t, score=0.2: sam(im, t, score), ims, prompt)
            if masks[0].any():
                break
        if not masks[0].any():
            return {"error": "SAM 3 found no item in frame 0", "item": label}
        if (d / "percep.npz").exists():  # depth doesn't depend on the prompt either (unscaled = divide the old scale out)
            b = np.load(d / "percep.npz")
            depth = b["depth"].astype(np.float32) / float(b["scale"])
        else:
            cwd = os.getcwd()
            try:
                os.chdir(DAE)
                fov = float(np.degrees(2 * np.arctan(SIZE / 2 / K[0])))
                depth = np.asarray(dm.moge_depth(list(paths), fov, dm.DepthConfig()))
            finally:
                os.chdir(cwd)
        # one scale for the clip: the item's seen extent in frame 0 = its known largest side
        mesh = Mesh(Path(models) / f"obj_{int(info['obj']):06d}.glb")
        # (robust extents: 5-95 % along the seen points' two main axes vs the model's two largest sides)
        known = np.sort(np.ptp(mesh.v, axis=0))[::-1][:2]
        p0 = backproject(depth[0], masks[0], K)
        q = (p0 - p0.mean(0)) @ np.linalg.svd(p0 - p0.mean(0), full_matrices=False)[2].T
        ext = np.sort(np.percentile(q, 95, axis=0) - np.percentile(q, 5, axis=0))[::-1][:2]
        s = float(np.median(known / np.maximum(ext, 1e-3)))
        depth = depth * s
        gt_c = np.linalg.inv(Tw[0]) @ np.r_[P[0][:3, 3], 1.0]  # the item's centre in camera 0 (to check the scale)
        seen_c = backproject(depth[0], masks[0], K).mean(0)
        base = d / "percep.npz"
        if base.exists():  # the hands don't depend on the item's prompt: reuse them
            b = np.load(base)
            uvs, rels, valid = b["uvs"], b["rels"], b["valid"]
        else:
            hand_masks = [[m for m in sam(Image.fromarray(c), "hand", 0.4)[0] if m.any()] for c in col]
            h, _, _ = hb.run_hands(list(paths), float(meta["fps"]), hand_masks)
            uvs, rels, valid = np.asarray(h.kp2d), np.asarray(h.rel3d), np.asarray(h.valid, bool)
        np.savez_compressed(cache, masks=np.packbits(np.array(masks), axis=-1), depth=depth.astype(np.float16), uvs=uvs,
                            rels=rels, valid=valid, scale=s)
    gt_c = np.linalg.inv(Tw[0]) @ np.r_[P[0][:3, 3], 1.0]  # the item's centre in camera 0 (to check the scale)
    seen_c = backproject(depth[0], masks[0], K).mean(0)
    to_w = lambda t, p: p @ Tw[t][:3, :3].T + Tw[t][:3, 3]  # noqa: E731
    hand = np.full((n, 21, 3), np.nan)
    for t in range(n):
        if valid[t]:
            j = lift_hand(uvs[t], rels[t], depth[t], K)
            if j is not None:
                if JOINT_FIT:
                    j = touch_fit(j, uvs[t], backproject(depth[t], masks[t], K), masks[t])
                hand[t] = to_w(t, j)
    obj_pts = [to_w(t, backproject(depth[t], masks[t], K)) for t in range(n)]
    allp = to_w(0, backproject(depth[0], ~masks[0], K))
    c0 = obj_pts[0].mean(0)
    near = allp[np.linalg.norm(allp - c0, axis=1) < 0.4]
    near = near[np.random.default_rng(0).choice(len(near), min(len(near), 20000), replace=False)]
    clip = Clip(label=label, fps=float(meta["fps"]), hand=hand, obj_pts=obj_pts, table_pts=near,
                video_uri=f"hot3d://{info['clip']}#{STREAM}", depth_mode="monocular_metric_depth",
                cam_pos=tuple(Tw[0][:3, 3]))
    draft = make_draft(clip)
    # scoring: as hot3d_draft (clean labelled fingertips at the labelled grasp, onto the mesh)
    t_move = next((t for t in range(n) if np.linalg.norm(P[t][:3, 3] - P[0][:3, 3]) > 0.01), n - 1)

    def mesh_d(t, p):
        Pi = np.linalg.inv(P[t])
        return mesh.tree.query(p @ Pi[:3, :3].T + Pi[:3, 3])

    t_g = next((t for t in range(t_move + 1) if not np.isnan(Hgt[t]).any()
                and mesh_d(t, Hgt[t])[0][THUMB] < 0.02 and any(mesh_d(t, Hgt[t])[0][j] < 0.02 for j in TIPS)), None)
    row = {"item": label, "scale": round(float(s), 3), "depth_ratio_vs_gt": round(float(seen_c[2] / gt_c[2]), 3),
           "item_centre_err_m": round(float(np.linalg.norm(seen_c - gt_c[:3])), 3), "hand_seen": round(float(valid.mean()), 2),
           "contract": check_draft(draft.skill), "primitive": draft.skill.object_abstraction.primitive_type,
           "evidence": {a: b for a, b in draft.evidence.items() if a != "wrist_path_obj"},
           "skill": json.loads(draft.skill.model_dump_json())}
    tip_err = np.linalg.norm(hand[:, [THUMB, 8, 12]] - Hgt[:, [THUMB, 8, 12]], axis=2)
    if np.isfinite(tip_err).any():
        row["hand_tip_err_m"] = round(float(np.nanmedian(tip_err)), 4)
    if t_g is not None:
        t_c = min(t_move, t_g + 2)
        dd, _ = mesh_d(t_c, Hgt[t_c])
        fingers = [j for j in TIPS if dd[j] < 0.02] or [8]
        Pi = np.linalg.inv(P[t_c])
        _, i_th = mesh.tree.query(Hgt[t_c][THUMB] @ Pi[:3, :3].T + Pi[:3, 3])
        _, i_fi = mesh.tree.query(Hgt[t_c][fingers].mean(0) @ Pi[:3, :3].T + Pi[:3, 3])
        gt = {"contact_thumb": mesh.at(P[0], mesh.dense[[i_th]])[0], "contact_finger": mesh.at(P[0], mesh.dense[[i_fi]])[0]}
        kc = draft.keypoints_cam()
        row["err_m"] = {k: round(float(np.linalg.norm(kc[k] - gt[k])), 4) for k in gt}
        row["pad_axis_err_deg"] = pad_axis_err(draft, gt["contact_thumb"], gt["contact_finger"])
        # the coarse what: part, side, pinch (roplay/vid2sim/what.py), against the labelled hand
        from roplay.vid2sim import what as W

        dw = W.draft_what(draft)
        pw = W.person_what(Hgt, t_c, float(meta["fps"]), (gt["contact_thumb"], gt["contact_finger"]), dw["up"])
        row["person_tilt_deg"] = round(float(pw["tilt_deg"]), 1)
        lo_, hi_ = mesh.v.min(0), mesh.v.max(0)
        pw["item"] = P[0][:3, :3] @ ((lo_ + hi_) / 2) + P[0][:3, 3]  # the item's real centre
        row["what"] = W.compare(dw, pw, P[0])
        row["what_item_frame"] = {k: v.tolist() for k, v in W.to_item_frame(dict(dw, centre=dw["centre"] - dw["item"] + pw["item"]), P[0]).items()}
        row["person_what_item_frame"] = {k: v.tolist() for k, v in W.to_item_frame(pw, P[0]).items()}
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("prep", "run"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--models", default="")
    ap.add_argument("--joint-fit", action="store_true")
    ap.add_argument("--vlm", default="", help="vlm_label.py output: item names / SAM 3 prompts / what from the video model")
    ap.add_argument("--stream", default=STREAM, help="1201-1: Quest 3 left (mono); 214-1: Aria RGB")
    ap.add_argument("--roll", type=float, default=ROLL_DEG, help="turn the pinhole so the image is upright")
    ap.add_argument("--rows", default="rows_rgb.jsonl")
    a = ap.parse_args()
    JOINT_FIT = a.joint_fit
    STREAM, ROLL_DEG = a.stream, a.roll
    if a.vlm:
        for line in open(a.vlm):
            r = json.loads(line)
            if r.get("takes"):
                VLM[r["clips"][0]] = r["takes"][0]
    if a.mode == "prep":
        prep(*a.args[:3])
    else:
        ROWS = a.rows
        run(a.args[0], a.models)
