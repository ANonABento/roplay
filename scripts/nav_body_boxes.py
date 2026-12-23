"""Regenerate configs/robots/agibot_g2_omnipicker_body_vox.npz: the G2's body above the chassis as 3 cm voxels in
base_link (each labelled with its part: torso, head, arm_l / arm_r, hand_l / hand_r), by FK of the official model in
the drive postures, its mesh surfaces sampled at <= 1 cm (sim_sensors doc: the LiDAR's self-occlusion and the bench's
whole-body contact check).

    python scripts/nav_body_boxes.py            # needs data/twin/g2 (or third_party/genie_sim_robot_model to build it)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "configs" / "robots" / "agibot_g2_omnipicker_body_vox.npz"
VOX = 0.03  # m
SAMPLE = 0.01  # m between surface samples


def part_of(body: str):
    if body.startswith("body_link") or body == "arm_base_link":
        return "torso", body
    if body.startswith("head"):
        return "head", "head"
    for s in "lr":
        if body.startswith(f"arm_{s}_link"):
            return f"arm_{s}", body
        if body.startswith(f"gripper_{s}") or body == f"arm_{s}_end_link":
            return f"hand_{s}", f"hand_{s}"
    return None, None


def surface(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Points on a mesh's triangles, <= SAMPLE apart (barycentric grid per triangle), plus its vertices."""
    out = [v]
    for f in faces:
        a, b, c = v[f[0]], v[f[1]], v[f[2]]
        k = int(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / SAMPLE) + 1
        if k <= 1:
            continue
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        ok = (i + j) <= k
        u, w = i[ok] / k, j[ok] / k
        out.append(a + u[:, None] * (b - a) + w[:, None] * (c - a))
    return np.vstack(out)


def voxels(m, d, mujoco, parts) -> tuple:
    bl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    Rb, pb = d.xmat[bl].reshape(3, 3), d.xpos[bl]
    cells: dict = {}
    for g in range(m.ngeom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        part, _key = part_of(body)
        if part is None:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            pts = surface(v, f)
        else:
            s = m.geom_size[g]
            e = (s[0], s[1] or s[0], s[2] or s[1] or s[0])
            g3 = [np.arange(-x, x + 1e-9, SAMPLE) for x in e]
            pts = np.stack(np.meshgrid(*g3, indexing="ij"), -1).reshape(-1, 3)
        w = pts @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        lb = (w - pb) @ Rb
        for ijk in {tuple(x) for x in np.floor(lb / VOX).astype(int)}:
            cells.setdefault(ijk, part)
    ijk = np.array(sorted(cells), float)
    return (ijk + 0.5) * VOX, np.array([parts.index(cells[tuple(int(x) for x in c)]) for c in ijk.astype(int)], np.int8)


def main() -> int:
    import mujoco

    from roplay.embodiment.profile import load_profile
    from roplay.runtime.navigation import drive_posture as dp
    from roplay.runtime.navigation import posture
    from roplay.sim.g2_model import load_model

    prof = load_profile("agibot_g2_omnipicker")
    m = load_model().compile()
    d = mujoco.MjData(m)
    parts = ["torso", "head", "arm_l", "arm_r", "hand_l", "hand_r"]
    out = {}
    for name, (body, style) in {"hips_crouch": (dp.snapshot_crouch(prof), "hips"),
                                "chest_upright": (dp.upright(prof), "chest")}.items():
        q = {**body, **posture.carry_pose(prof, style).q}
        d.qpos[:] = 0.0
        for j, v in q.items():
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]] = v
        mujoco.mj_forward(m, d)
        c, p = voxels(m, d, mujoco, parts)
        out[f"{name}_xyz"] = c.astype(np.float32)
        out[f"{name}_part"] = p
        print(name, len(c), "voxels", {k: int((p == i).sum()) for i, k in enumerate(parts)})
    np.savez_compressed(OUT, parts=np.array(parts), vox=np.float32(VOX), **out)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
