"""Scratch: which world obstacles are within the gap of cuRobo's spheres at each leg's start / goal."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from curobo_5090_bench import SHOULDER, v2_robot_cfg, _patch_curobo  # noqa: E402

from curobo.types import JointState  # noqa: E402
from curobo._src.types.robot import RobotCfg  # noqa: E402
from curobo._src.robot.kinematics.kinematics import Kinematics  # noqa: E402

d = Path(sys.argv[1])
L = json.loads((d / "legs.json").read_text())
world = yaml.safe_load((d / "world.yml").read_text())
_patch_curobo()


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_dist(P, pose, dims):
    R, t = quat_mat(pose[3:]), np.array(pose[:3])
    lp = (P - t) @ R
    h = np.array(dims) / 2
    q = np.abs(lp) - h
    out = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(q.max(1), 0)
    return out + inside


for leg in L["legs"]:
    rc = yaml.safe_load((d / leg["robot_cfg"]).read_text())
    kin = rc["robot_cfg"]["kinematics"]
    mv = tuple(leg["moving_links"])
    keep = lambda n: n.startswith(mv) and not n.startswith(SHOULDER)  # noqa: E731  (as the bench)
    kin["collision_link_names"] = [n for n in kin["collision_link_names"] if keep(n)]
    kin["collision_spheres"] = {n: v for n, v in kin["collision_spheres"].items() if keep(n)}
    rc2 = v2_robot_cfg(rc, d.parent / "_urdf")
    kc = Kinematics(RobotCfg.create(rc2).kinematics)
    wl = yaml.safe_load((d / leg["world_locked"]).read_text()) or {}
    names = leg["skills_path"]["joint_names"]
    for tag, q in (("start", leg["start"]), ("goal", leg["goal"])):
        js = JointState.from_position(torch.tensor([[q[j] for j in names]], device="cuda"), joint_names=names)
        st = kc.compute_kinematics(js)
        S = st.robot_spheres.reshape(-1, 4).cpu().numpy()
        S = S[S[:, 3] > 0]
        rows = []
        for src, w in (("world", world), ("locked", wl)):
            for n, c in (w.get("cuboid") or {}).items():
                dd = box_dist(S[:, :3], c["pose"], c["dims"]) - S[:, 3]
                rows.append((float(dd.min()), src, n))
            for n, c in (w.get("mesh") or {}).items():
                m = trimesh.load(str(d / c["file_path"]), force="mesh")
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = quat_mat(c["pose"][3:]), c["pose"][:3]
                m.apply_transform(T)
                _, dist, _ = trimesh.proximity.closest_point(m, S[:, :3])
                inside = m.contains(S[:, :3]) if m.is_watertight else np.zeros(len(S), bool)
                dd = np.where(inside, -dist, dist) - S[:, 3]
                rows.append((float(dd.min()), src, n))
            for n, c in (w.get("cylinder") or {}).items():
                R, t = quat_mat(c["pose"][3:]), np.array(c["pose"][:3])
                lp = (S[:, :3] - t) @ R
                rr = np.linalg.norm(lp[:, :2], axis=1) - c["radius"]
                hz = np.abs(lp[:, 2]) - c["height"] / 2
                dd = np.where((rr > 0) | (hz > 0), np.hypot(np.maximum(rr, 0), np.maximum(hz, 0)), np.maximum(rr, hz)) - S[:, 3]
                rows.append((float(dd.min()), src, n))
        rows.sort()
        close = [f"{src}:{n} {v * 1e3:.1f}mm" for v, src, n in rows if v < 0.02][:8]
        print(f"leg {leg['k']} {leg['stage']} {tag}: {len(S)} spheres; < 20 mm: {close or 'none'}")
