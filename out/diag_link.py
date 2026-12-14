"""Scratch: at one leg's start/goal, cuRobo's spheres nearest a world geom (per link) vs the twin's own
geom distance (MuJoCo, what our gate measures).

usage: diag_link.py LOOK_DIR LEG_K start|goal OBSTACLE_GEOM
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from curobo_5090_bench import SHOULDER, v2_robot_cfg, _patch_curobo  # noqa: E402

from curobo.types import JointState  # noqa: E402
from curobo._src.types.robot import RobotCfg  # noqa: E402
from curobo._src.robot.kinematics.kinematics import Kinematics  # noqa: E402

from roplay.sim.robot import SimRobot  # noqa: E402
from roplay.sim.tabletop import load, to_scene  # noqa: E402

d, k, which, obst = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
L = json.loads((d / "legs.json").read_text())
leg = next(x for x in L["legs"] if x["k"] == k)
world = yaml.safe_load((d / "world.yml").read_text())
c = (world.get("cuboid") or {})[obst]
_patch_curobo()


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_dist(P, pose, dims):
    R, t = quat_mat(pose[3:]), np.array(pose[:3])
    q = np.abs((P - t) @ R) - np.array(dims) / 2
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


rc = yaml.safe_load((d / leg["robot_cfg"]).read_text())
kin = rc["robot_cfg"]["kinematics"]
mv = tuple(leg["moving_links"])
keep = lambda n: n.startswith(mv) and not n.startswith(SHOULDER)  # noqa: E731
kin["collision_link_names"] = [n for n in kin["collision_link_names"] if keep(n)]
kin["collision_spheres"] = {n: v for n, v in kin["collision_spheres"].items() if keep(n)}
kc = Kinematics(RobotCfg.create(v2_robot_cfg(rc, d.parent / "_urdf")).kinematics)
names = leg["skills_path"]["joint_names"]
q = leg[which]
st = kc.compute_kinematics(JointState.from_position(torch.tensor([[q[j] for j in names]], device="cuda"), joint_names=names))
S = st.robot_spheres.reshape(-1, 4).cpu().numpy()
dist = box_dist(S[:, :3], c["pose"], c["dims"]) - S[:, 3]
order = np.argsort(dist)
print("nearest spheres (mm):", [(int(i), round(float(dist[i]) * 1e3, 1), round(float(S[i, 3]) * 1e3, 1)) for i in order[:6]])

# which link: count spheres per link in collision_link_names order
cnt = []
for n in kin["collision_link_names"]:
    cnt += [n] * len(kin["collision_spheres"].get(n) or [])
if len(cnt) == len(S):
    print("links:", [cnt[i] for i in order[:6]])
else:
    print("sphere count mismatch", len(cnt), len(S))

# the twin's distance (what our gate measures)
s = L["summary"]
r = SimRobot(scene=to_scene(load(s["scene"])), start_joints=s["start_joints"], sensor_noise=False)
m, dd = r.m, mujoco.MjData(r.m)
dd.qpos[:] = np.array(leg["qpos0"])  # the leg's own start (gripper width included)
for j, v in q.items():
    dd.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]] = v
mujoco.mj_forward(m, dd)
go = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, obst)
rows = []
ft = np.zeros(6)
for g in range(m.ngeom):
    b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
    if b.startswith(mv) and not b.startswith(SHOULDER):
        rows.append((mujoco.mj_geomDistance(m, dd, g, go, 0.2, ft), b, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)))
rows.sort(key=lambda r: r[0])
print("twin geoms nearest", obst, "(mm):", [(round(v * 1e3, 1), b, n) for v, b, n in rows[:5]])
