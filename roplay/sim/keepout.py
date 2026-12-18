"""Space within the arm's reach that nobody has looked at: kept out of in the rehearsal.

    ko = KeepOut.from_meas(meas, model)       # None when the scene has no views (old scenes: not checked)
    ko.clearance(points)                      # m from each floor-frame point to the nearest unseen space

The scene's views (`TabletopMeas.views`: the head look it came from; a head sweep left / right or a
LiDAR scan adds more) say what was seen. Everything else within REACH_M of the robot's centre, from
the floor to Z_TOP, is unknown: outside every view's image (beside and behind the robot, right under
the head) or under the table plane past the table's edges (the table top hides it from the head).
Free all the same: what is solid in the twin anyway (inside the table or the bin) and the space the
robot itself took at each look (its surface grown by ROBOT_FREE).

It is a grid (RES), not geometry in the twin: hundreds of boxes would slow every arm plan; the
rehearsal's clearance gate checks the robot's surface points against its distance field instead, so
the planner doesn't avoid unseen space -- a plan through it fails the rehearsal (look there first).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import mujoco
import numpy as np
from scipy import ndimage

REACH_M = 1.3  # m, horizontally from the robot's centre: what the arms (with the torso) can get to
Z_TOP = 1.6  # m
# Up to this far over the table only: things stand on the floor or the table and walls reach down into
# this band, while above it (round the head, over the view's top edge) is the arms' own air. An
# assumption, said in the note (a shelf or a lamp hanging over the table wouldn't be caught unseen).
ABOVE_TABLE = 0.45  # m
FLOOR_Z = 0.03  # m
RES = 0.02  # m
ROBOT_FREE = 0.06  # m: unseen space this close to the robot at a look is free (the robot was there)
# The head can't see round its own shoulders (it looks down past them): the space within this of each
# shoulder joint -- where the upper arm and elbow swing in every move -- is taken as the robot's own,
# free. An assumption, said in the note; a look to the side (head sweep) is what would check it.
SHOULDER_FREE = 0.45  # m: the upper arm (0.29 m on the G2) and the near half of the forearm
SHOULDER_BODIES = ("arm_l_link2", "arm_r_link2")
ROBOT = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
VIEW_MAX_BOXES = 4000  # KeepOut.to_view: more boxes than this and the plan view gets a coarser grid (~40 KB at full res)


def _sees(T: np.ndarray, intr, size, p: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    c = (p - t) @ R
    z = c[:, 2]
    fx, fy, cx, cy = intr
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = fx * c[:, 0] / z + cx, fy * c[:, 1] / z + cy
    w, h = size
    return (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)


def _geom_surface(m: mujoco.MjModel, g: int, step: float) -> np.ndarray:
    """Points on geom g's surface about `step` apart, in the geom's own frame."""
    t, size = m.geom_type[g], m.geom_size[g]
    G = mujoco.mjtGeom
    if t == G.mjGEOM_SPHERE:
        n = max(12, int(4 * np.pi * size[0] ** 2 / step ** 2))
        k = np.arange(n) + 0.5
        z = 1 - 2 * k / n
        a = np.pi * (1 + 5 ** 0.5) * k
        r = np.sqrt(1 - z * z)
        return size[0] * np.c_[r * np.cos(a), r * np.sin(a), z]
    if t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        R, h = size[0], size[1]
        na = max(8, int(2 * np.pi * R / step))
        nz = max(2, int(2 * h / step) + 1)
        a, z = np.meshgrid(np.linspace(0, 2 * np.pi, na, endpoint=False), np.linspace(-h, h, nz))
        side = np.c_[R * np.cos(a).ravel(), R * np.sin(a).ravel(), z.ravel()]
        caps = []
        for sz in (-1, 1):
            if t == G.mjGEOM_CAPSULE:
                cap = _geom_hemi(R, step)
                cap[:, 2] = sz * (h + cap[:, 2])
            else:
                rr, aa = np.meshgrid(np.linspace(0, R, max(2, int(R / step) + 1)), np.linspace(0, 2 * np.pi, na, endpoint=False))
                cap = np.c_[(rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel(), np.full(rr.size, sz * h)]
            caps.append(cap)
        return np.concatenate([side, *caps])
    if t == G.mjGEOM_BOX:
        out = []
        for ax in range(3):
            o = [i for i in range(3) if i != ax]
            u, v = (np.linspace(-size[i], size[i], max(2, int(2 * size[i] / step) + 1)) for i in o)
            U, V = np.meshgrid(u, v)
            for sg in (-1, 1):
                f = np.zeros((U.size, 3))
                f[:, o[0]], f[:, o[1]], f[:, ax] = U.ravel(), V.ravel(), sg * size[ax]
                out.append(f)
        return np.concatenate(out)
    if t == G.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        rng = np.random.default_rng(int(g))
        n = int(min(20000, max(1, area.sum() / step ** 2 * 3)))
        tri = rng.choice(len(f), n, p=area / area.sum()) if area.sum() > 0 else rng.integers(0, len(f), n)
        r1, r2 = rng.random(n), rng.random(n)
        sq = np.sqrt(r1)
        pts = np.r_[(1 - sq)[:, None] * a[tri] + (sq * (1 - r2))[:, None] * b[tri] + (sq * r2)[:, None] * c[tri], v]
        _, keep = np.unique(np.floor(pts / step).astype(np.int64), axis=0, return_index=True)  # ~one per step
        return pts[np.sort(keep)]
    return np.zeros((0, 3))


def _geom_hemi(R: float, step: float) -> np.ndarray:
    n = max(6, int(2 * np.pi * R ** 2 / step ** 2))
    k = np.arange(n) + 0.5
    z = k / n
    a = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return R * np.c_[r * np.cos(a), r * np.sin(a), z]


def robot_surface(m: mujoco.MjModel, step: float = 0.03, prefixes: Sequence[str] = ROBOT) -> tuple:
    """(geom ids (N,), local points (N, 3)): points about `step` apart on the robot's collision geoms
    (bodies named with `prefixes`), each in its geom's frame (move them with d.geom_xpos / geom_xmat);
    sorted by geom."""
    gids, pts = [], []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if not m.body(m.geom_bodyid[g]).name.startswith(tuple(prefixes)):
            continue
        local = _geom_surface(m, g, step)
        if len(local):
            gids.append(np.full(len(local), g))
            pts.append(local)
    if not gids:
        return np.zeros(0, int), np.zeros((0, 3))
    return np.concatenate(gids), np.concatenate(pts)


def world_points(d: mujoco.MjData, gids: np.ndarray, local: np.ndarray) -> np.ndarray:
    R = d.geom_xmat[gids].reshape(-1, 3, 3)
    return np.einsum("nij,nj->ni", R, local) + d.geom_xpos[gids]


class KeepOut:
    def __init__(self, unseen: np.ndarray, lo: np.ndarray, res: float, note: Dict):
        self.unseen, self.lo, self.res, self.note = unseen, lo, res, note
        # distance from each cell centre to the nearest unseen cell's boundary
        self.dist = (ndimage.distance_transform_edt(~unseen) * res - res / 2).astype(np.float32) if unseen.any() \
            else np.full(unseen.shape, np.inf, np.float32)

    @classmethod
    def from_meas(cls, meas, m: mujoco.MjModel, res: float = RES) -> Optional["KeepOut"]:
        """The unseen space of a tabletop scene (its views), with the robot model the rehearsal uses
        (for the robot's own space at each look). None: the scene has no views."""
        views = list(getattr(meas, "views", None) or [])
        if not views:
            return None
        z_top = min(Z_TOP, float(meas.table.height) + ABOVE_TABLE)
        lo = np.array([-REACH_M, -REACH_M, FLOOR_Z])
        n = np.ceil(np.array([2 * REACH_M, 2 * REACH_M, z_top - FLOOR_Z]) / res).astype(int)
        axes = [lo[i] + (np.arange(n[i]) + 0.5) * res for i in range(3)]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        within = np.hypot(C[:, 0], C[:, 1]) < REACH_M
        seen = np.zeros(len(C), bool)
        for v in views:
            seen |= _sees(np.asarray(v.T, float), v.intrinsics, v.size, C)
        unseen = within & ~seen
        # under the table plane past its edges: hidden by the table top from the (first) view
        t = meas.table
        eye = np.asarray(views[0].T, float)[:3, 3]
        low = within & seen & (C[:, 2] < t.height - res / 2)
        hidden = np.zeros(len(C), bool)
        if low.any():
            V = C[low]
            a = (t.height - eye[2]) / (V[:, 2] - eye[2])
            q = eye[:2] + a[:, None] * (V[:, :2] - eye[:2])
            on = (a > 0) & (a < 1) & _over_table(t, q[:, 0], q[:, 1])
            hidden[np.flatnonzero(low)[on]] = True
        unseen |= hidden
        unseen &= ~_solid(meas, C)
        g = unseen.reshape(tuple(n))
        # the robot's own space at each look
        d = mujoco.MjData(m)
        gids, local = robot_surface(m, step=res)
        own = np.zeros(g.shape, bool)
        shoulder = np.zeros(g.shape, bool)
        for v in views:
            d.qpos[:] = m.qpos0
            for name, q in (v.joints or {}).items():
                try:
                    d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
                except KeyError:
                    pass
            mujoco.mj_kinematics(m, d)
            P = world_points(d, gids, local)
            ijk = np.floor((P - lo) / res).astype(int)
            ok = ((ijk >= 0) & (ijk < n)).all(1)
            own[tuple(ijk[ok].T)] = True
            for sb in SHOULDER_BODIES:
                try:
                    c = d.body(sb).xpos
                except KeyError:
                    continue
                shoulder |= (np.linalg.norm(C - c, axis=1) < SHOULDER_FREE).reshape(g.shape)
        k = int(np.ceil(ROBOT_FREE / res))
        ball = np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1), axis=-1) <= k
        own = ndimage.binary_dilation(own, structure=ball)
        freed = int((g & own).sum())
        g &= ~own
        freed_sh = int((g & shoulder).sum())
        g &= ~shoulder
        note = {"views": [v.source for v in views], "unseen_m3": round(float(g.sum()) * res ** 3, 3),
                "under_table_m3": round(float((hidden.reshape(g.shape) & g).sum()) * res ** 3, 3),
                "robot_own_freed_m3": round(freed * res ** 3, 3),
                "assumed_free": f"within {SHOULDER_FREE:.2f} m of each shoulder (the head can't see round them): "
                                f"{freed_sh * res ** 3:.3f} m3; above {z_top:.2f} m (table + {ABOVE_TABLE:.2f})",
                "reach_m": REACH_M, "res_m": res}
        return cls(g, lo, res, note)

    def to_view(self, max_boxes: int = VIEW_MAX_BOXES) -> Dict:
        """The unseen space as boxes, for the console's plan view (pick_place writes it to <run>.gate.json):
        {"frame": "floor", "lo": [x, y, z] (m, the grid's corner), "res": m per cell, "shape": [nx, ny, nz],
        "boxes": [[i0, j0, k0, i1, j1, k1], ...] (cell indices, ends exclusive), "note"}. Cells of the
        gate's own grid merged into boxes; when that is more than max_boxes, a coarser grid where a cell
        is unseen if any of its fine cells is (drawn a little bigger, never smaller): "res" says which."""
        from roplay.perception.eyes.obstacles import merge_boxes

        g, f = self.unseen, 1
        boxes = merge_boxes(g)
        while len(boxes) > max_boxes and f < 4:
            f += 1
            n = -(-np.array(self.unseen.shape) // f) * f
            pad = np.zeros(n, bool)
            pad[:g.shape[0], :g.shape[1], :g.shape[2]] = self.unseen
            g = pad.reshape(n[0] // f, f, n[1] // f, f, n[2] // f, f).any((1, 3, 5))
            boxes = merge_boxes(g)
        return {"frame": "floor", "lo": [round(float(x), 4) for x in self.lo], "res": round(self.res * f, 4),
                "shape": [int(x) for x in g.shape], "boxes": [list(b) for b in boxes], "note": self.note}

    def clearance(self, P: np.ndarray) -> np.ndarray:
        """m from each point to the nearest unseen space (inf outside the grid: past reach)."""
        ijk = np.floor((np.asarray(P, float) - self.lo) / self.res).astype(int)
        ok = ((ijk >= 0) & (ijk < self.unseen.shape)).all(1)
        out = np.full(len(ijk), np.inf, np.float32)
        out[ok] = self.dist[tuple(ijk[ok].T)]
        return out


def _over_table(t, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Robot-frame points over the table's top, turned by its yaw (TableMeas.yaw, SIM-19/SIM-15: a turned table's
    ends were off by the yaw here). A TableMeas-like without `contains`: square, as before."""
    if hasattr(t, "contains"):
        return np.asarray(t.contains(x, y), bool)
    return (x >= t.near_x) & (x <= t.near_x + t.depth) & (np.abs(y - t.y) <= t.length / 2)


def _solid(meas, C: np.ndarray) -> np.ndarray:
    """Cell centres inside the twin's table or bin (solid there anyway; a tub's outline narrows to its
    bottom: the space beside its sloping walls is not)."""
    t = meas.table
    top = t.top_at(C[:, 0], C[:, 1]) if hasattr(t, "top_at") else t.height  # (its measured tilt too)
    hit = _over_table(t, C[:, 0], C[:, 1]) & (C[:, 2] <= top)
    b = meas.bin
    ca, sa = np.cos(b.yaw), np.sin(b.yaw)
    dx, dy = C[:, 0] - b.x, C[:, 1] - b.y
    u, v = ca * dx + sa * dy, -sa * dx + ca * dy
    hx, hy = b.half_at(C[:, 2] - b.z) if hasattr(b, "half_at") else (b.size[0] / 2, b.size[1] / 2)
    hit |= (np.abs(u) <= hx) & (np.abs(v) <= hy) & (C[:, 2] >= b.z) & (C[:, 2] <= b.z + b.size[2])
    return hit


__all__: List[str] = ["KeepOut", "REACH_M", "robot_surface", "world_points"]
