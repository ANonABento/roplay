"""Robot self-filter: which 3-D points are the robot itself. Built from the robot model alone, so
it works for any arm, gripper or hand the model describes (swap the end effector -> swap the model).

    sf = SelfFilter.for_model(model)
    robot = sf.mask(points_floor, joints)      # bool per point

How:
- Once per model: every robot body's geoms (meshes: points sampled on their triangles; primitives:
  on their surfaces) go into a padded voxel set in that body's own frame.
- Per look: FK at the recorded joints puts each body in place; a point is robot if it falls in a
  body's voxels (tested in that body's frame, after a bounding-sphere prefilter).
- Joints with no reading (the fingers today: the saved joints don't include them): every
  *driven* joint without a reading is swept over its range, its mimic followers moved with it
  (MuJoCo joint equalities = URDF <mimic>, how grippers and hands are usually described), and the
  union is robot. With the reading recorded, it's exact.

Points are in the floor frame of `roplay.perception.eyes.scene` (the model's world: the robot
stands at the origin).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import mujoco
import numpy as np

PAD = 0.03  # m around the robot's surface: depth (~5 mm) + camera -> base (~1 cm) + covers, cables and sag
#            the model lacks (real forearm slivers sat 1.5-3 cm off the URDF surface, 2026-12-01)
BODY_PADS = ((r"^gripper_[lr]_camera_link$", 0.06),)  # (body name regex, pad m): the real wrist camera module, its
#            bracket and cable stand out of the URDF's camera link (a ~10 cm tall sliver 6-7 cm from it on every
#            real look of 12-03/04 with the right gripper parked, read registered; it became 'the smallest one')
RES = 0.01  # m voxel
SWEEP = 7  # samples over an unknown joint's range (plus random mixes when several are unknown)
PLAY_SAMPLES = 3  # a read joint with play (`mask(play=...)`): its reading and reading +- play


@dataclass
class _Body:
    bid: int
    keys: np.ndarray  # sorted int64 voxel keys, body frame
    centre: np.ndarray  # body frame centre of its points
    radius: float  # bounding sphere incl. pad
    surface: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # body frame surface samples (~1 cm)
    name: str = ""


def _key(ijk: np.ndarray) -> np.ndarray:
    ijk = ijk.astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def _unkey(k: np.ndarray) -> np.ndarray:
    """_key's inverse: int64 keys -> (N, 3) int64 voxel indices."""
    m = (1 << 21) - 1
    return np.stack([(k >> 42) & m, (k >> 21) & m, k & m], 1) - (1 << 20)


def _key_offset(o: np.ndarray) -> np.ndarray:
    """Key change for a voxel offset: _key(ijk + o) == _key(ijk) + _key_offset(o) while every field stays
    within its 21 bits (the bias keeps fields non-negative, so the bit-or is a sum: no borrows)."""
    o = o.astype(np.int64)
    return o[:, 0] * (1 << 42) + o[:, 1] * (1 << 21) + o[:, 2]


def _surface_points(m: mujoco.MjModel, g: int, step: float) -> np.ndarray:
    """Points on geom g's surface, in its body's frame."""
    t = m.geom_type[g]
    size = m.geom_size[g]
    rng = np.random.default_rng(g)
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        n = int(min(200000, max(len(v), area.sum() / (step * step) * 2)))
        tri = rng.choice(len(f), n, p=area / area.sum()) if area.sum() > 0 else rng.integers(0, len(f), n)
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        local = (1 - s)[:, None] * a[tri] + (s * (1 - r2))[:, None] * b[tri] + (s * r2)[:, None] * c[tri]
        local = np.r_[local, v]
    else:
        # primitives: sample a box/sphere/capsule/cylinder by their extents (a box over-covers: safe)
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            half = np.array([size[0]] * 3)
        elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            half = np.array([size[0], size[0], size[1] + (size[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            half = size.copy()
        else:  # planes, heightfields: not robot parts
            return np.zeros((0, 3))
        k = [max(2, int(np.ceil(2 * h / step)) + 1) for h in half]
        g3 = np.stack(np.meshgrid(*[np.linspace(-h, h, n) for h, n in zip(half, k)], indexing="ij"), -1).reshape(-1, 3)
        local = g3
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return local @ R.reshape(3, 3).T + m.geom_pos[g]


def _equality_followers(m: mujoco.MjModel) -> Dict[int, List[tuple]]:
    """driver joint id -> [(follower joint id, polycoef)] from joint equalities (URDF mimic)."""
    out: Dict[int, List[tuple]] = {}
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] >= 0:
            out.setdefault(int(m.eq_obj2id[e]), []).append((int(m.eq_obj1id[e]), m.eq_data[e][:5].copy()))
    return out


class SelfFilter:
    _cache: Dict[tuple, "SelfFilter"] = {}

    def __init__(self, m: mujoco.MjModel, pad: float = PAD, res: float = RES, root: Optional[str] = None,
                 body_pad: Optional[Callable[[str], float]] = None):
        """pad: m around every body; body_pad(name) -> pad overrides it per body (default: BODY_PADS,
        then `pad`)."""
        self.m, self.d = m, mujoco.MjData(m)
        self.pad, self.res = pad, res
        if body_pad is None:
            rules = [(re.compile(rx), pd) for rx, pd in BODY_PADS]

            def body_pad(name: str) -> float:
                return next((pd for rx, pd in rules if rx.match(name)), pad)
        self.follow = _equality_followers(m)
        followers = {f for v in self.follow.values() for f, _ in v}
        # joints that something drives (actuated), not followers: the ones that can have readings
        self.driven = [int(m.actuator_trnid[i, 0]) for i in range(m.nu)
                       if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and int(m.actuator_trnid[i, 0]) not in followers]
        rootid = m.body(root).id if root else 0
        self.bodies: List[_Body] = []
        offs: Dict[float, np.ndarray] = {}

        def offsets(pd: float) -> np.ndarray:
            if pd not in offs:
                grow = int(np.ceil(pd / res))
                o = np.stack(np.meshgrid(*[np.arange(-grow, grow + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
                offs[pd] = o[np.linalg.norm(o, axis=1) * res <= pd + 1e-9]
            return offs[pd]

        for b in range(1, m.nbody):
            if rootid and not self._under(b, rootid):
                continue
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            pts = [_surface_points(m, g, res / 2) for g in geoms]
            pts = [p for p in pts if len(p)]
            if not pts:
                continue
            p = np.concatenate(pts)
            pd = float(body_pad(m.body(b).name))
            # the padded voxel set as sorted unique int64 keys: 1-D uniques on keys, the pad added in key space
            # (np.unique(axis=0) on (N, 3) rows took ~95 % of the robot model load: 7.8 s here, ~23 s on the Thor;
            # same set, same order: keys sort like (i, j, k) rows)
            k0 = np.unique(_key(np.floor(p / res)))
            keys = np.unique((k0[:, None] + _key_offset(offsets(pd))[None]).ravel())
            c = p.mean(0)
            surf = _unkey(np.unique(_key(np.round(p / 0.01)))) * 0.01  # ~1 cm samples, for distance()
            self.bodies.append(_Body(b, keys, c, float(np.linalg.norm(p - c, axis=1).max() + pd + res),
                                     surf, m.body(b).name))

    def _under(self, b: int, root: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = int(self.m.body_parentid[b])
        return False

    @classmethod
    def for_model(cls, m: mujoco.MjModel, pad: float = PAD, body_pad: Optional[Callable[[str], float]] = None,
                  key: str = "") -> "SelfFilter":
        """One filter per model (and per `key`, for a filter with other pads: give each a name)."""
        k = (id(m), key)
        if k not in cls._cache:
            cls._cache[k] = cls(m, pad=pad, body_pad=body_pad)
        return cls._cache[k]

    # --- joints ------------------------------------------------------------------------------------
    def _set(self, q: Mapping[int, float]) -> None:
        m, d = self.m, self.d
        for j, v in q.items():
            d.qpos[m.jnt_qposadr[j]] = v
        for drv, fs in self.follow.items():  # mimic: follower = poly(driver)
            x = d.qpos[m.jnt_qposadr[drv]]
            for f, c in fs:
                d.qpos[m.jnt_qposadr[f]] = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4

    def configs(self, joints: Mapping[str, float], play: Optional[Mapping[str, float]] = None
                ) -> List[Dict[int, float]]:
        """Joint settings to test: the readings, with every driven joint that has none swept over its range, and every
        read joint named in `play` ({name: rad}: how far its reading may be off) swept over reading +- play (within
        its range): PLAY_SAMPLES settings when nothing is unknown, else alongside the unknown joints' SWEEP."""
        m = self.m
        known: Dict[int, float] = {}
        for n, v in joints.items():
            try:
                known[m.joint(n).id] = float(v)
            except KeyError:
                pass
        unknown = [j for j in self.driven if j not in known and m.jnt_limited[j]]
        loose: List[int] = []
        bounds: List[tuple] = []
        for j in unknown:
            loose.append(j)
            bounds.append((m.jnt_range[j, 0], m.jnt_range[j, 1]))
        for n, dq in (play or {}).items():
            try:
                j = m.joint(n).id
            except KeyError:
                continue
            if j in known and dq > 0:
                lo_j, hi_j = known[j] - dq, known[j] + dq
                if m.jnt_limited[j]:
                    lo_j, hi_j = max(lo_j, m.jnt_range[j, 0]), min(hi_j, m.jnt_range[j, 1])
                loose.append(j)
                bounds.append((lo_j, hi_j))
        if not loose:
            return [known]
        lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
        n_t = SWEEP if unknown else PLAY_SAMPLES
        ts = [np.full(len(loose), t) for t in np.linspace(0, 1, n_t)]
        if len(unknown) > 2:  # many unknown (a hand): random mixes too
            rng = np.random.default_rng(0)
            ts += list(rng.random((4 * SWEEP, len(loose))))
        return [{**known, **dict(zip(loose, lo + t * (hi - lo)))} for t in ts]

    @property
    def still_step_rad(self) -> float:
        """The summed joint change (rad) under which a joint reading places every robot point within RES / 2 of the
        last tested one: a point r from a joint's axis moves <= r x |dq|, and r <= the robot's span (twice the farthest
        body point from the model origin, at qpos0). A scan's joint window (watch_timing rule 3) is thinned with it:
        the readings skipped are within half a voxel of a tested one (the 3 cm PAD covers it). Thinning can only leave
        robot points unmasked (a false person: a stop), never mask a person."""
        if not hasattr(self, "_still"):
            m, d = self.m, self.d
            d.qpos[:] = m.qpos0
            mujoco.mj_kinematics(m, d)
            span = 2.0 * max(float(np.linalg.norm(d.xpos[b.bid] + d.xmat[b.bid].reshape(3, 3) @ b.centre)) + b.radius
                             for b in self.bodies)
            self._still = (self.res / 2.0) / span
        return self._still

    def thin(self, window: Sequence[Mapping[str, float]], first: Mapping[str, float]) -> List[Mapping[str, float]]:
        """The joint readings of `window` worth a test after `first`: each kept one differs from the last kept (first
        included) by more than still_step_rad summed over the joints they share."""
        step, out, last = self.still_step_rad, [], first
        for q in window:
            if q is first:
                continue
            if sum(abs(float(v) - float(last[k])) for k, v in q.items() if k in last) > step:
                out.append(q)
                last = q
        return out

    def unknown_joints(self, joints: Mapping[str, float]) -> List[str]:
        names = set(joints)
        return [self.m.joint(j).name for j in self.driven if self.m.joint(j).name not in names and self.m.jnt_limited[j]]

    # --- the test ----------------------------------------------------------------------------------
    def mask(self, pts: np.ndarray, joints: Mapping[str, float],
             play: Optional[Mapping[str, float]] = None) -> np.ndarray:
        """True for points that are the robot (any of the joint settings in `configs(joints, play)`)."""
        from scipy.spatial import cKDTree

        m, d = self.m, self.d
        hit = np.zeros(len(pts), bool)
        if not len(pts):
            return hit
        cfgs = self.configs(joints, play)
        moving: Optional[set] = None
        # the bounding-sphere prefilter through one tree of the cloud (a ball query per body) instead of a
        # distance to every point per body and setting (~110 passes over ~190 k points: 0.33 s of each look on
        # the 5090 box); the same `< r^2` test then runs on the ball's points, so the answer is the same
        tree = cKDTree(pts, balanced_tree=False, compact_nodes=False)
        for i, q in enumerate(cfgs):
            d.qpos[:] = m.qpos0
            self._set(q)
            mujoco.mj_kinematics(m, d)
            if i == 1:  # after the first setting, only bodies the swept joints move need re-testing
                moving = self._moved_bodies(cfgs[0], cfgs[1])
            for b in self.bodies:
                if moving is not None and b.bid not in moving:
                    continue
                R = d.xmat[b.bid].reshape(3, 3)
                c = d.xpos[b.bid] + R @ b.centre
                cand = np.sort(np.asarray(tree.query_ball_point(c, b.radius * (1 + 1e-9) + 1e-9), dtype=np.intp))
                cand = cand[~hit[cand]]
                near = cand[np.einsum("ij,ij->i", pts[cand] - c, pts[cand] - c) < b.radius ** 2]
                if not len(near):
                    continue
                local = (pts[near] - d.xpos[b.bid]) @ R
                k = _key(np.floor(local / self.res))
                pos = np.searchsorted(b.keys, k)
                pos[pos >= len(b.keys)] = 0
                hit[near[b.keys[pos] == k]] = True
        return hit

    def distance(self, pts: np.ndarray, joints: Mapping[str, float], bodies: Optional[str] = None) -> np.ndarray:
        """Distance (m, ~5 mm resolution) from each point to the nearest robot body surface (only bodies
        whose name matches the regex `bodies`, if given), over every joint setting in `configs`."""
        out = np.full(len(pts), np.inf)
        if not len(pts):
            return out
        for tree in self._trees(joints, bodies):
            out = np.minimum(out, tree.query(pts)[0])
        return out

    def _trees(self, joints: Mapping[str, float], bodies: Optional[str]) -> list:
        """One cKDTree of the selected bodies' surfaces per joint setting in `configs`, kept for the last few
        (joints, bodies): a look asks distance() ~10 times with the same joints (robot_part, scene regions,
        tidy), and each call rebuilt every tree. Same answers (exact nearest-neighbour queries)."""
        from scipy.spatial import cKDTree

        key = (tuple(sorted((str(k), v) for k, v in joints.items())), bodies)
        cache = self.__dict__.setdefault("_tree_cache", {})
        if key not in cache:
            m, d = self.m, self.d
            rx = re.compile(bodies) if bodies else None
            sel = [b for b in self.bodies if rx is None or rx.match(b.name)]
            trees = []
            if sel:
                for q in self.configs(joints):
                    d.qpos[:] = m.qpos0
                    self._set(q)
                    mujoco.mj_kinematics(m, d)
                    P = np.concatenate([b.surface @ d.xmat[b.bid].reshape(3, 3).T + d.xpos[b.bid] for b in sel])
                    trees.append(cKDTree(P))
            if len(cache) >= 4:
                cache.pop(next(iter(cache)))
            cache[key] = trees
        return cache[key]

    def _moved_bodies(self, q0: Mapping[int, float], q1: Mapping[int, float]) -> set:
        changed = [j for j in q1 if q0.get(j) != q1[j]]
        changed += [f for j in changed for f, _ in self.follow.get(j, [])]
        roots = frozenset(int(self.m.jnt_bodyid[j]) for j in changed)
        # the same unknown joints every look (the fingers): the body tree walk was ~3 ms of a ~12 ms person-watch
        # frame (12-15 replay), so it's kept per set of moved roots
        memo = self.__dict__.setdefault("_moved_memo", {})
        if roots not in memo:
            memo[roots] = {b.bid for b in self.bodies if any(self._under(b.bid, r) for r in roots)}
        return memo[roots]
