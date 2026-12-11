"""Offline: which LiDAR points are the robot itself, from the 2026-11-28 sweeps at many base spots.
Points that stay put in base_link while the robot moves are self hits. Compares that to our current
filter (perception.lidar.SELF_BOX) and the obstacle band the base planner uses.

    .venv/bin/python scripts/analysis/lidar_self_1128.py -> data/robot/g2_2026-11-28/lidar_self_analysis.json + .npz
"""

import json
from pathlib import Path

import numpy as np

from roplay.embodiment import load_profile
from roplay.perception.lidar import OBSTACLE_BAND, SELF_BOX, base_link_height, scan_to_base
from roplay.robot import LidarScan
from roplay.sim.g2_model import load_model

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "data" / "robot" / "g2_2026-11-28"
P = load_profile("agibot_g2_omnipicker")
BASE_Z = base_link_height(load_model().compile(), P)
LIVOX = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [0, 4, 8], "itemsize": 22})
VOX = 0.03
SELF_R = 1.1  # m: the arms reach ~0.8 m out
LIDAR = {"front": "lidar_front", "back": "lidar_rear"}


def to_base(raw, key):
    p = np.frombuffer(raw.tobytes(), dtype=LIVOX)
    xyz = np.c_[p["x"], p["y"], p["z"]].astype(np.float32)
    xyz = xyz[np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0.05)]
    return scan_to_base(LidarScan(LIDAR[key], 0.0, xyz), P)


def spots():
    """{spot id: {lidar: [Nx3 arrays]}} for the base session (arms fixed, robot at different spots)."""
    out = {}
    for j in sorted((SNAP / "base").glob("*.json")):
        rec = json.load(open(j))
        z = np.load(j.with_name(j.stem + "_lidar.npz"))
        for tag in ("before", "after"):
            o = rec[f"tf_{tag}"].get("odom")
            if not o:
                continue
            sid = tuple(np.round(np.array(o["t"][:2]) / 0.03).astype(int))  # odom origin seen from base_link
            for key in LIDAR:
                for i in range(3):
                    k = f"{tag}_{key}_{i}"
                    if k in z.files:
                        out.setdefault(sid, {}).setdefault(key, []).append(to_base(z[k], key))
    return out


def vox(p):
    return set(map(tuple, np.floor(p / VOX).astype(int)))


if __name__ == "__main__":
    S = spots()
    print(f"{len(S)} distinct base spots", {k: len(v.get('front', [])) for k, v in S.items()})
    res, keep = {}, {}
    for key in LIDAR:
        occ = [vox(np.vstack(S[s][key])) for s in S if key in S[s]]
        cnt = {}
        for o in occ:
            for v in o:
                cnt[v] = cnt.get(v, 0) + 1
        # the robot only drove along x, so planes parallel to x (floor, ceiling, side walls) also stay
        # put: only count voxels near the robot and off the floor
        def near(v):
            c = (np.array(v) + 0.5) * VOX
            return np.hypot(c[0], c[1]) < SELF_R and c[2] + BASE_Z > 0.04
        self_vox = {v for v, c in cnt.items() if c >= 0.9 * len(occ) and near(v)}
        # neighbours of self voxels count too (sweep-to-sweep jitter)
        grow = {(a + i, b + j, c + k) for a, b, c in self_vox for i in (-1, 0, 1) for j in (-1, 0, 1)
                for k in (-1, 0, 1)}
        allp = np.vstack([np.vstack(S[s][key]) for s in S if key in S[s]])
        vk = np.floor(allp / VOX).astype(int)
        is_self = np.array([tuple(v) in grow for v in vk]) & (np.hypot(allp[:, 0], allp[:, 1]) < SELF_R) \
            & (allp[:, 2] + BASE_Z > 0.04)
        in_box = (np.abs(allp[:, 0]) < SELF_BOX[0]) & (np.abs(allp[:, 1]) < SELF_BOX[1])
        h = allp[:, 2] + BASE_Z
        band = (h > OBSTACLE_BAND[0]) & (h < OBSTACLE_BAND[1])
        sp = allp[is_self]
        res[key] = dict(
            spots=len(occ), points=int(len(allp)), self_frac=float(is_self.mean()),
            self_caught_by_box=float((is_self & in_box).sum() / max(1, is_self.sum())),
            self_outside_box=int((is_self & ~in_box).sum()),
            self_outside_box_in_band=int((is_self & ~in_box & band).sum()),
            world_lost_in_box=int((~is_self & in_box).sum()),
            world_lost_in_box_frac=float((~is_self & in_box).sum() / max(1, (~is_self).sum())),
            self_x=[float(v) for v in np.percentile(sp[:, 0], [1, 99])],
            self_y=[float(v) for v in np.percentile(sp[:, 1], [1, 99])],
            self_h=[float(v) for v in np.percentile(sp[:, 2] + BASE_Z, [1, 99])],
            self_voxels=len(self_vox),
            band_outside_xy=[float(v) for v in np.percentile(allp[is_self & ~in_box & band][:, :2], [5, 50, 95], axis=0).ravel()]
            if (is_self & ~in_box & band).any() else [])
        print(key, json.dumps(res[key]))
        rng = np.random.default_rng(0)
        idx = rng.choice(len(allp), min(len(allp), 6000), replace=False)
        keep[f"{key}_pts"] = allp[idx].astype(np.float32)
        keep[f"{key}_self"] = is_self[idx]
        keep[f"{key}_selfvox"] = np.array(sorted(self_vox), dtype=np.int16)
    json.dump(dict(base_z=BASE_Z, vox=VOX, self_box=SELF_BOX, band=OBSTACLE_BAND, **res),
              open(SNAP / "lidar_self_analysis.json", "w"), indent=1)
    np.savez_compressed(SNAP / "lidar_self_analysis.npz", **keep)
