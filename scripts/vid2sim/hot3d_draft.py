"""The draft pipeline on HOT3D Quest 3 clips, with the dataset's hand tracks standing in for the
Quest's own hand joints and its object poses standing in for mesh + model-based tracking.

This is the data we'll record ourselves: a Quest 3 on someone's head, the headset's hand joints
(world frame, metric) and the item's mesh posed per frame (SAM 3D Objects + FoundationPose in the
plan). Here both come from HOT3D's annotations (UmeTrack hands, object poses), optionally with
Quest-like noise added to the hand (`--hand-noise`, metres per joint; Quest 3 vs mocap: ~1.7 cm).

Per clip: the item the hand lifts (>= 3 cm, starting at rest on the table) becomes the draft's
object; the table plane comes from the resting objects (no gravity in the data: the plane through
their lowest points, up = towards the headset). Scored like DexYCB: the draft's contact keypoints
against the labelled (noise-free) fingertips at the labelled grasp, moved onto the mesh.

    python scripts/vid2sim/hot3d_draft.py data/hot3d/quest3/clip-*.tar --models data/hot3d/models --out out/hot3d
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.vid2sim.contract import check_draft  # noqa: E402
from roplay.vid2sim.extract import pad_axis_err, THUMB, TIPS, Clip, make_draft  # noqa: E402

FPS = 30.0
PAD_AXIS = "contacts"
USE_MESH = False  # --use-mesh: the item's own (posed) model for contacts and pads
# canonical (hand_tracking_toolkit) landmarks -> MediaPipe's 21: 0-4 tips thumb..little, 5 wrist,
# 6-7 thumb, 8-10 index, 11-13 middle, 14-16 ring, 17-19 little (base to tip); thumb CMC is missing
CANON_TO_MP = [5, None, 6, 7, 0, 8, 9, 10, 1, 11, 12, 13, 2, 14, 15, 16, 3, 17, 18, 19, 4]


def to_mp(c: np.ndarray) -> np.ndarray:
    out = np.zeros((21, 3))
    for i, k in enumerate(CANON_TO_MP):
        out[i] = c[k] if k is not None else (c[5] + c[6]) / 2
    return out


def T(j):
    from hand_tracking_toolkit import math_utils

    return math_utils.quat_trans_to_matrix(*j["quaternion_wxyz"], *j["translation_xyz"])


def load_clip(path: Path):
    import torch
    from hand_tracking_toolkit.dataset import decode_hand_pose
    from hand_tracking_toolkit.hand_models.umetrack_hand_model import forward_kinematics
    from hand_tracking_toolkit.hand_models.umetrack_hand_model import from_json as ume_from_json

    tar = tarfile.open(path)
    names = set(tar.getnames())
    ume = ume_from_json(json.load(tar.extractfile("__hand_shapes.json__"))["umetrack"])
    frames = sorted({n.split(".")[0] for n in names if n[0].isdigit()})
    objs, hands, cams = [], [], []
    for fid in frames:
        o = json.load(tar.extractfile(f"{fid}.objects.json"))
        objs.append({k: T(v[0]["T_world_from_object"]) for k, v in o.items()})
        h = {}
        if f"{fid}.hands.json" in names:
            for side, pc in decode_hand_pose(json.load(tar.extractfile(f"{fid}.hands.json"))).items():
                if pc.umetrack is not None:
                    with torch.no_grad():
                        lm, _, _ = forward_kinematics(pc.umetrack, ume, requires_mesh=False)
                    h[side.value] = to_mp(lm.numpy().reshape(-1, 3))
        hands.append(h)
        c = json.load(tar.extractfile(f"{fid}.cameras.json"))
        cams.append(np.mean([T(v["T_world_from_camera"])[:3, 3] for v in c.values()], axis=0))
    return objs, hands, np.array(cams)


class Mesh:
    def __init__(self, path: Path, n: int = 4000):
        import trimesh
        from scipy.spatial import cKDTree

        m = trimesh.load(path, force="mesh")
        if np.ptp(m.vertices, axis=0).max() > 5.0:  # BOP models are in mm
            m.apply_scale(0.001)
        self.v = np.asarray(m.vertices)
        self.pts = np.asarray(m.sample(n))
        self.dense = np.asarray(m.sample(40000))
        self.tree = cKDTree(self.dense)

    def at(self, Tm, pts=None):
        p = self.pts if pts is None else pts
        return p @ Tm[:3, :3].T + Tm[:3, 3]


def run_clip(path: Path, models: Path, names: dict, noise: float, rng) -> dict:
    objs, hands, cams = load_clip(path)
    nT = len(objs)
    ids = [k for k in objs[0] if all(k in o for o in objs)]
    if len(ids) < 2:
        return {"error": "fewer than 2 objects tracked through the clip"}
    meshes = {k: Mesh(models / f"obj_{int(k):06d}.glb") for k in ids}
    # up: the plane of the resting objects' centres, pointing to the headset
    C = np.array([objs[0][k][:3, 3] for k in ids])
    if len(ids) >= 3:
        up = np.linalg.svd(C - C.mean(0))[2][-1]
    else:  # two objects: no plane; use the most vertical-looking of the world axes the data hints at
        up = np.array([0.0, 1.0, 0.0])
    if (cams[0] - C.mean(0)) @ up < 0:
        up = -up
    lows = {k: float(np.min(meshes[k].at(objs[0][k], meshes[k].v) @ up)) for k in ids}
    table_h = float(np.median(list(lows.values())))
    # the item that goes up >= 3 cm from rest on the table
    rise = {k: max(float(np.min(meshes[k].at(o[k], meshes[k].v) @ up)) - lows[k] for o in objs) for k in ids}
    k = max(rise, key=rise.get)
    if rise[k] < 0.03 or abs(lows[k] - table_h) > 0.015:
        return {"error": f"no pick from the table (best rise {rise[k] * 100:.1f} cm)"}
    # the hand that does it: nearest the item when it is highest
    t_top = int(np.argmax([float(np.min(meshes[k].at(o[k], meshes[k].v) @ up)) for o in objs]))
    side = min(hands[t_top], key=lambda s: np.linalg.norm(hands[t_top][s].mean(0) - objs[t_top][k][:3, 3]), default=None)
    if side is None:
        return {"error": "no hand at the lift"}
    clean = np.array([hands[t].get(side, np.full((21, 3), np.nan)) for t in range(nT)])
    hand = clean + rng.normal(0, noise / np.sqrt(3), clean.shape) if noise > 0 else clean.copy()
    obj_pts = [meshes[k].at(objs[t][k]) for t in range(nT)]
    # table points: a disc on the plane around the item
    c0 = objs[0][k][:3, 3]
    e1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    uv = rng.uniform(-0.35, 0.35, (6000, 2))
    base = c0 - (c0 @ up - table_h) * up
    table = base + uv[:, :1] * e1 + uv[:, 1:] * e2 + rng.normal(0, 0.002, (6000, 1)) * up
    label = names.get(str(int(k)), f"object {k}")
    clip = Clip(label=label, fps=FPS, hand=hand, obj_pts=obj_pts, table_pts=table,
                video_uri=f"hot3d://{path.stem}", depth_mode="none", cam_pos=tuple(cams[0]),
                item_surface=meshes[k].at(objs[0][k], meshes[k].dense[::4]) if USE_MESH else None,
                mesh_uri=f"hot3d://object_models/obj_{int(k):06d}.glb" if USE_MESH else "")
    draft = make_draft(clip, pad_axis=PAD_AXIS)
    # ground truth: clean fingertips at the labelled grasp, onto the mesh, in the item's rest pose
    M = meshes[k]
    P0 = objs[0][k]

    def mesh_d(t, p):
        Pi = np.linalg.inv(objs[t][k])
        return M.tree.query(p @ Pi[:3, :3].T + Pi[:3, 3])

    t_move = next((t for t in range(nT) if np.linalg.norm(objs[t][k][:3, 3] - objs[0][k][:3, 3]) > 0.01), nT - 1)
    t_g = None
    for t in range(t_move + 1):
        if np.isnan(clean[t]).any():
            continue
        d, _ = mesh_d(t, clean[t])
        if d[THUMB] < 0.02 and any(d[j] < 0.02 for j in TIPS):
            t_g = t
            break
    row = {"clip": path.stem, "item": label, "obj": k, "rise_m": round(rise[k], 3), "side": side,
           "hand_noise_m": noise, "contract": check_draft(draft.skill), "primitive": draft.skill.object_abstraction.primitive_type,
           "dims": draft.skill.object_abstraction.dimensions_m,
           "evidence": {a: b for a, b in draft.evidence.items() if a != "wrist_path_obj"}}
    if t_g is not None:
        t_c = min(t_move, t_g + 6)
        d, _ = mesh_d(t_c, clean[t_c])
        fingers = [j for j in TIPS if d[j] < 0.02] or [8]
        Pi = np.linalg.inv(objs[t_c][k])
        to_model = lambda p: p @ Pi[:3, :3].T + Pi[:3, 3]  # noqa: E731
        _, i_th = M.tree.query(to_model(clean[t_c][THUMB]))
        _, i_fi = M.tree.query(to_model(clean[t_c][fingers].mean(0)))
        gt = {"contact_thumb": M.at(P0, M.dense[[i_th]])[0], "contact_finger": M.at(P0, M.dense[[i_fi]])[0]}
        kc = draft.keypoints_cam()
        row["err_m"] = {n: round(float(np.linalg.norm(kc[n] - gt[n])), 4) for n in gt}
        row["pad_axis_err_deg"] = pad_axis_err(draft, gt["contact_thumb"], gt["contact_finger"])
        from roplay.vid2sim import what as W

        dw = W.draft_what(draft)
        pw = W.person_what(clean, t_c, FPS, (gt["contact_thumb"], gt["contact_finger"]), dw["up"])
        lo_, hi_ = M.v.min(0), M.v.max(0)
        pw["item"] = P0[:3, :3] @ ((lo_ + hi_) / 2) + P0[:3, 3]  # the item's real centre
        row["what"] = W.compare(dw, pw, P0)
        row["what_item_frame"] = {k: v.tolist() for k, v in W.to_item_frame(dict(dw, centre=dw["centre"] - dw["item"] + pw["item"]), P0).items()}
        row["person_what_item_frame"] = {k: v.tolist() for k, v in W.to_item_frame(pw, P0).items()}
        row["gt"] = {"t_move": t_move, "t_grasp": t_g, "t_contact": t_c, "fingers": fingers}
    P0i = np.linalg.inv(P0)
    row["off_surface_m"] = {n: round(float(M.tree.query(v @ P0i[:3, :3].T + P0i[:3, 3])[0]), 4)
                            for n, v in draft.keypoints_cam().items()}
    row["skill"] = json.loads(draft.skill.model_dump_json())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tars", nargs="+")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hand-noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pad-axis", default="contacts", choices=("contacts", "mcp"))
    ap.add_argument("--use-mesh", action="store_true")
    a = ap.parse_args()
    global PAD_AXIS, USE_MESH
    PAD_AXIS, USE_MESH = a.pad_axis, a.use_mesh
    models = Path(a.models)
    info = json.loads((models / "models_info.json").read_text()) if (models / "models_info.json").exists() else {}
    names = {k: (v.get("name") or v.get("label") or f"object {k}").replace("_", " ") for k, v in info.items()} \
        if isinstance(info, dict) else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / f"rows_noise{a.hand_noise:.3f}{'_mcp' if a.pad_axis == 'mcp' else ''}{'_mesh' if a.use_mesh else ''}.jsonl"
    rng = np.random.default_rng(a.seed)
    with rows_path.open("w") as f:
        for t in a.tars:
            try:
                row = run_clip(Path(t), models, names, a.hand_noise, rng)
            except Exception as e:  # noqa: BLE001
                import traceback

                row = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-500:]}
            row.setdefault("clip", Path(t).stem)
            f.write(json.dumps(row, default=float) + "\n")
            e = row.get("err_m", {})
            print(row["clip"], row.get("item", ""), {n: round(v * 100, 1) for n, v in e.items()}, row.get("primitive", ""),
                  row.get("error", ""), "contract ok" if row.get("contract") == [] else row.get("contract", ""), flush=True)


if __name__ == "__main__":
    main()
