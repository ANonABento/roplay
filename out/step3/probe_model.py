import time

import mujoco
import numpy as np

from roplay.sim.robot import SimRobot
from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                    items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.075, 0.075, 0.075], x=0.64,
                                    y=-0.12, yaw=0.0, mass=0.1)])
r = SimRobot(scene=to_scene(meas), sensor_noise=False)
m, P = r.m, r.profile
names = [m.body(b).name for b in range(m.nbody)]
print("arm_base_link" in names, [n for n in names if "arm_base" in n or n.startswith("body_link5")])
for arm, sp in P.arms.items():
    ee = P.end_effectors[sp.end_effector]
    print(arm, sp.joints[-1], ee.joint, ee.open_command, ee.closed_command, ee.m_per_unit)
for b in range(m.nbody):
    n = m.body(b).name
    if n.startswith(("bin", "table")):
        gs = [(g, mujoco.mjtGeom(m.geom_type[g]).name, np.round(m.geom_size[g], 4).tolist()) for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        print(n, gs)
for n in ("gripper_r_outer_link4", "gripper_r_inner_link4", "gripper_r_base_link", "arm_r_link7"):
    b = m.body(n).id
    gs = [(mujoco.mjtGeom(m.geom_type[g]).name, int(m.mesh_vertnum[m.geom_dataid[g]]) if m.geom_type[g] == 7 else None)
          for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    print(n, "parent", m.body(int(m.body(n).parentid[0])).name, gs)
from roplay.sim.curobo_export import _geom_points
for n in ("gripper_r_outer_link4", "gripper_r_inner_link4"):
    b = m.body(n).id
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]):
            Pp = _geom_points(m, g)
            ev = np.linalg.svd(Pp - Pp.mean(0), compute_uv=False)
            ext = np.ptp(Pp @ np.linalg.svd(Pp - Pp.mean(0))[2].T, axis=0)
            print(n, "extent along principal axes mm", np.round(ext * 1e3, 1))
# EDT timing on the full grid
from roplay.sim.curobo_plan import unseen_esdf_np
U = np.zeros((130, 130, 79), bool)
U[60:90, 40:80, 20:60] = True
t = time.perf_counter()
s = unseen_esdf_np(U, 0.02, 0.02, dims_cells=[260, 260, 158])
print("esdf", s.shape, round(time.perf_counter() - t, 2), "s")
