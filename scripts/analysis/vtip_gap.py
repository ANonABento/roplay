# Run 8: the OmniPicker pads gap profile (official meshes) at given gripper angles. PYTHONPATH=. python scripts/analysis/vtip_gap.py -0.12 -0.165
"""Run 8: the OmniPicker finger pads' gap profile along the approach axis vs the gripper angle (official meshes)."""
import json, sys
import numpy as np, mujoco
from roplay.sim import g2_model

xml = g2_model.ensure_built()
m = mujoco.MjModel.from_xml_path(str(xml))
d = mujoco.MjData(m)
s = "r"
drv = None
for j in range(m.njnt):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    if n and "gripper_r" in n and "inner_joint1" in n:
        drv = n
print("driver", drv)
# mimic equalities: solve by forward sim with the driver held, or just set all linkage via equality: use mj_forward + relax
def set_angle(a):
    mujoco.mj_resetData(m, d)
    # drive by actuator + step a while with gravity off
    m.opt.gravity[:] = 0
    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, drv)
    for i in range(m.nu):
        d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] if m.actuator_trntype[i] == 0 else 0
    d.ctrl[aid] = a
    for _ in range(3000):
        mujoco.mj_step(m, d)
    return d.qpos[m.jnt_qposadr[m.joint(drv).id]]

def pad_pts(side):
    body = d.body(f"gripper_{s}_{side}_link4")
    base = d.body(f"gripper_{s}_base_link")
    Rb = base.xmat.reshape(3, 3)
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == body.id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
    return (np.vstack(pts) - base.xpos) @ Rb

out = {}
for a in [float(x) for x in sys.argv[1:]] or [-0.10, -0.12, -0.15, -0.165, -0.2]:
    q = set_angle(a)
    pi, po = pad_pts("inner"), pad_pts("outer")
    zt = min(pi[:, 2].max(), po[:, 2].max())
    prof = []
    for dz in np.arange(0.0, 0.045, 0.0025):
        z = zt - dz
        si = pi[np.abs(pi[:, 2] - z) < 0.0015]; so = po[np.abs(po[:, 2] - z) < 0.0015]
        if len(si) and len(so):
            prof.append((round(dz * 1000, 1), round((so[:, 1].min() - si[:, 1].max()) * 1000, 2)))
    gap = g2_model.fingertip_gap(m, d, s)
    out[a] = {"q": round(float(q), 4), "tip_site_gap_mm": round(gap * 1000, 2), "profile_dz_gap_mm": prof}
    print(a, out[a]["q"], "site gap", out[a]["tip_site_gap_mm"])
    for p in prof: print("   ", p)
