"""The ik op's frame convention: poses of gripper_{s}_base_link (MuJoCo FK at known arm joints, in the arm base's
frame, through the TCP site and back as rank_grips does) -> cuRobo IK must succeed at ~0 error (empty world)."""
import mujoco
import numpy as np

from roplay.sim.curobo_service import Client, _T, _pose7, _side, service_model

m, P = service_model()
c = Client(timeout_s=30)
rng = np.random.default_rng(0)
for arm in ("right", "left"):
    sp = P.arms[arm]
    ee = sp.end_effector
    ab = m.body("arm_base_link").id
    lid, sid = m.body(f"gripper_{_side(arm)}_base_link").id, m.site(f"{ee}_tcp").id
    poses, qs = [], []
    for k in range(6):
        d = mujoco.MjData(m)
        q = {}
        for j in sp.joints:
            lo, hi = sp.safe_range(j) if hasattr(sp, "safe_range") else m.jnt_range[m.joint(j).id]
            mid, half = (lo + hi) / 2, (hi - lo) / 2
            q[j] = float(mid + 0.4 * half * rng.uniform(-1, 1))
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = q[j]
        mujoco.mj_kinematics(m, d)
        Tbw = np.linalg.inv(_T(d.xpos[ab], d.xmat[ab]))
        T_ls = np.linalg.inv(_T(d.xpos[lid], d.xmat[lid])) @ _T(d.site_xpos[sid], d.site_xmat[sid])
        Tws = _T(d.site_xpos[sid], d.site_xmat[sid])
        poses.append(_pose7(Tbw @ Tws @ np.linalg.inv(T_ls)))
        qs.append(q)
    r = c.send({"op": "ik", "leg": {"arm": arm, "poses": poses, "world": {}, "fingers": {}, "held": None, "voxel": None}})
    print(arm, {k: r.get(k) for k in ("ok", "why", "success", "pos_err", "rot_err", "ms", "world_how")})
    far = [[p[0] + 0.5, *p[1:]] for p in poses]  # half out of reach: the L-BFGS pass runs
    for _ in range(3):
        r = c.send({"op": "ik", "leg": {"arm": arm, "poses": poses + far, "world": {}, "fingers": {}, "held": None,
                                        "voxel": None}})
        print("  mixed:", r.get("success"), r.get("ms"))
