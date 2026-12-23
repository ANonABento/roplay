"""The scene as a distance field, stage 1's clearance proxy: WorldField, the item's own signed distance and the one
cache of fields per scene (moved from roplay/motion/grasp_search.py, which still offers every name). This module
never imports grasp_search.py."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import mujoco
import numpy as np

from roplay.motion.grasp_search_common import FIELD_RES

# =========================================================================================================
# The scene as a distance field (stage 1's clearance proxy)
# =========================================================================================================
class WorldField:
    """Distance (m) from any point to the scene's things (everything but the robot, the floor and the item
    being picked), from a FIELD_RES grid's distance transform: cheap for thousands of points at once. It
    reads up to ~FIELD_RES short or long; stage 1 allows that (FIELD_SLACK), the exact checks don't."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, skip: Sequence[str], lo, hi, res: float = FIELD_RES):
        from scipy import ndimage

        robot = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
        self.lo, self.res = np.asarray(lo, float), res
        n = np.maximum(1, np.ceil((np.asarray(hi, float) - self.lo) / res).astype(int))
        occ = np.zeros(n, bool)
        ax = [self.lo[i] + (np.arange(n[i]) + 0.5) * res for i in range(3)]
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            name = m.body(m.geom_bodyid[g]).name
            if name.startswith(robot) or any(name.startswith(s) for s in skip):
                continue
            c, Rg, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), int(m.geom_type[g])
            size = m.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                half = size.copy()
            elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                half = np.array([size[0], size[0], size[1] + (size[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                half = np.full(3, size[0])
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                half = None  # its bounding box in its own frame (aabb), else the bounding sphere
                aabb = m.geom_aabb[g] if hasattr(m, "geom_aabb") else None
                if aabb is not None:
                    c = c + Rg @ aabb[:3]
                    half = aabb[3:].copy()
                else:
                    half = np.full(3, m.geom_rbound[g])
            else:
                half = np.full(3, m.geom_rbound[g])
            ext = np.abs(Rg) @ half + res
            i0 = np.clip(np.floor((c - ext - self.lo) / res).astype(int), 0, n)
            i1 = np.clip(np.ceil((c + ext - self.lo) / res).astype(int), 0, n)
            if np.any(i1 <= i0):
                continue
            X, Y, Z = np.meshgrid(ax[0][i0[0]:i1[0]], ax[1][i0[1]:i1[1]], ax[2][i0[2]:i1[2]], indexing="ij")
            L = (np.stack([X, Y, Z], -1) - c) @ Rg  # in the geom's frame
            # a cell is occupied when its centre is inside; a thin part (a bin wall) at least one cell thick
            thin = res / 2 + 1e-9
            if t in (mujoco.mjtGeom.mjGEOM_CYLINDER,):
                inside = (np.hypot(L[..., 0], L[..., 1]) <= max(size[0], thin)) & (np.abs(L[..., 2]) <= max(size[1], thin))
            else:
                inside = np.all(np.abs(L) <= np.maximum(half, thin), -1)
            occ[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] |= inside
        self.dist = (ndimage.distance_transform_edt(~occ) * res - res / 2).astype(np.float32) if occ.any() \
            else np.full(n, np.inf, np.float32)
        self.shape = n

    def __call__(self, P: np.ndarray) -> np.ndarray:
        ijk = np.floor((np.asarray(P, float) - self.lo) / self.res).astype(int)
        ok = ((ijk >= 0) & (ijk < self.shape)).all(-1)
        out = np.full(ijk.shape[:-1], np.inf, np.float32)
        out[ok] = self.dist[tuple(ijk[ok].T)]
        return out


def _item_sdf(P: np.ndarray, centre, extents, yaw: Optional[float], tilt: Optional[np.ndarray] = None) -> np.ndarray:
    """Signed distance (m) from points (..., 3) to the item's box (yaw) or upright cylinder (yaw None); `tilt`: the
    rotation (the points' frame) that stands it along its own up on a tilted top (its yaw about that axis)."""
    L = np.asarray(P, float) - np.asarray(centre, float)
    if tilt is not None:
        L = L @ tilt  # (into the item's own frame)
    hz = extents[2] / 2
    if yaw is None:
        r = min(extents[0], extents[1]) / 2
        dr = np.hypot(L[..., 0], L[..., 1]) - r
        dz = np.abs(L[..., 2]) - hz
        out = np.hypot(np.maximum(dr, 0), np.maximum(dz, 0))
        return np.where((dr < 0) & (dz < 0), np.maximum(dr, dz), out)
    c, s = math.cos(yaw), math.sin(yaw)
    u = c * L[..., 0] + s * L[..., 1]
    v = -s * L[..., 0] + c * L[..., 1]
    q = np.stack([np.abs(u) - extents[0] / 2, np.abs(v) - extents[1] / 2, np.abs(L[..., 2]) - hz], -1)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


_FIELDS: Dict[bytes, WorldField] = {}


def _field_for(m, d, item: str, lo, hi) -> WorldField:
    """The scene's field, made once per scene geometry (a rehearsal's tries rebuild the twin; the scene is the same)."""
    import hashlib

    h = hashlib.sha1()
    for a in (m.geom_type, m.geom_size, d.geom_xpos.round(4), d.geom_xmat.round(4), np.asarray(lo), np.asarray(hi)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(item.encode())
    key = h.digest()
    f = _FIELDS.get(key)
    if f is None:
        if len(_FIELDS) > 8:
            _FIELDS.clear()
        f = _FIELDS[key] = WorldField(m, d, (item,), lo, hi)
    return f
