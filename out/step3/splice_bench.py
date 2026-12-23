"""One-off: replace the bench's moved helpers (v2_robot_cfg .. Planner) with imports from roplay.sim.curobo_plan."""
from pathlib import Path

p = Path("scripts/curobo_5090_bench.py")
s = p.read_text()
a = s.index("def v2_robot_cfg(")
b = s.index("def cmd_plan(a)")
new = '''# (moved to roplay.sim.curobo_plan, shared with the planner service roplay.sim.curobo_service)
from roplay.sim.curobo_plan import Planner, own_voxels as _own_voxels, v2_robot_cfg  # noqa: E402,F401
from roplay.sim.curobo_plan import drop_item as _drop_item, shrink_item as _shrink_item  # noqa: E402,F401
from roplay.sim.curobo_plan import metrics_cfg as _metrics, patch_curobo as _patch_curobo  # noqa: E402,F401


def unseen_voxel(d: Path, world_gap: float, margin: float = 0.008, up: int = 2) -> dict:
    """Unseen space (the look's keepout grid, keepout.npz) as one cuRobo ESDF voxel grid instead of ~2,300
    merged cuboids (those cost ~1 s per plan: every robot sphere against every box). The ESDF and its
    shift: roplay.sim.curobo_plan.unseen_esdf_np (a robot sphere keeps `margin` from unseen space instead
    of world_gap). Outside the grid cuRobo reads "free", as the gate does."""
    import mujoco
    import numpy as np

    from roplay.sim.curobo_plan import unseen_esdf_np, unseen_voxel_world

    z = np.load(d / "keepout.npz")
    U, lo, res, Tfb = z["unseen"].astype(bool), np.asarray(z["lo"], float), float(z["res"]), z["T_floor_to_base"]
    sdf = unseen_esdf_np(U, res, world_gap, margin=margin, up=up)
    r = res / up
    centre = lo + np.array(sdf.shape) * r / 2
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(Tfb[:3, :3]).ravel())
    c = Tfb[:3, :3] @ centre + Tfb[:3, 3]
    out = unseen_voxel_world(sdf, r, [*c, *q])
    out["_note"] = {"shape": list(U.shape), "cells_unseen": int(U.sum()), "margin_m": margin, "shift_m": world_gap - margin}
    return out


'''
p.write_text(s[:a] + new + s[b:])
print("ok", len(s), "->", len(p.read_text()))
