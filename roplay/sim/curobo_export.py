"""G2 -> cuRobo export: the robot (URDF + collision spheres + limits + locked joints) and the scene
(table, bin, items, seen obstacles, unseen space) in cuRobo's config format, plus the free-space legs a
rehearsal planned, for planning them again on a CUDA GPU (scripts/curobo_5090_bench.py).

    out = export_look("data/robot/a1/cube_1205/scene.yaml", "obj_4", joints, "right", "out/curobo/cube_1205")

What is exported (docs/research/landscape/fast_planning.md section 3; spec in curobo_5090_spec.md):
- robot_<width>.yml per gripper width a leg needs: cuRobo's robot_cfg (kinematics: urdf_path, base_link,
  ee_link, collision_link_names, collision_spheres, collision_sphere_buffer per link, self-collision
  ignore pairs + buffer, lock_joints, cspace: joint names, retract config, velocity limits). The URDF is the
  twin's own (data/twin/g2/mj<ver>/g2.urdf, built by roplay.sim.g2_model with the profile's joint limits);
  the planned joints' limits are the profile's SAFE ranges (reported less limit_margin_rad), the velocity
  limit the 0.3 rad/s cap. Joints not planned (torso, head, the other arm) are locked where the leg starts;
  the gripper is locked at the leg's width (the driver joint and every mimic joint of the linkage).
- collision spheres: the twin's arm spheres as they are (the gate's own geometry); every other robot
  link's collision geoms (convex meshes, boxes, cylinders) fitted with spheres here (`fit_link_spheres`:
  covering spheres around k-means groups of surface points, the fewest that stick out <= FIT_PROTRUDE);
  `sphere_coverage` reports how far the twin's geometry sticks out of each link's spheres (the
  under-coverage, mm, on fresh surface points 2 mm apart), which becomes that link's sphere buffer so the
  spheres cover the twin, and how far the spheres stick out (protrusion: free space given away).
- world.yml: cuboids / cylinders / spheres / meshes (OBJ files) for every world geom the gate checks
  (klass _WORLD), in the URDF base_link's frame at the look; unseen space (roplay.sim.keepout) as merged
  cuboids (the gate's grid, its cells merged) and as the raw grid (keepout.npz).
- legs.json: each free-space leg of the rehearsal (split="carry": reach, carry, retreat, home): the arm,
  start / goal joints, locked joints, the gripper width, the held item (attached object), the skills' own
  path (t, q) with its gate check, and the full twin state at the leg start (for our verifier).

cuRobo's schema here is v1's (robot_cfg.kinematics...; world cuboid/mesh/cylinder dicts, pose
[x, y, z, qw, qx, qy, qz]); v2 (v0.8+) loads configs through resolve_config and its exact YAML keys were
not confirmed from its docs on 12-06: the bench script converts at load if v2 refuses them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

ROBOT_PREFIXES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
FIT_PROTRUDE = 0.010  # m: covering spheres may stick out this far past the twin's geoms (fewer spheres)
FIT_KS = (4, 6, 8, 12, 16, 24, 32, 48, 64)  # sphere counts tried per link, smallest first
FIT_TOL = 0.004  # m: the inscribed fit's coverage tolerance
FIT_MAX = 64  # spheres per link at most
SURF_STEP = 0.002  # m between the surface points the coverage is measured on
_T = mujoco.mjtGeom


# --- sphere fitting -------------------------------------------------------------------------------------------
def _geom_points(m: mujoco.MjModel, g: int) -> Optional[np.ndarray]:
    """A convex geom's corner / vertex points in its body's frame (None: a sphere, handled exactly)."""
    t, s = m.geom_type[g], m.geom_size[g]
    if t == _T.mjGEOM_MESH:
        k = m.geom_dataid[g]
        a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
        P = m.mesh_vert[a:a + n].astype(float)
    elif t == _T.mjGEOM_BOX:
        P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s[:3]
    elif t == _T.mjGEOM_CYLINDER:
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a)], 1)
        P = np.vstack([np.c_[ring, np.full(48, -s[1])], np.c_[ring, np.full(48, s[1])]])
    elif t == _T.mjGEOM_CAPSULE:
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        u = np.linspace(-np.pi / 2, np.pi / 2, 9)
        sph = np.array([[np.cos(b) * np.cos(c), np.cos(b) * np.sin(c), np.sin(b)] for b in u for c in a]) * s[0]
        P = np.vstack([sph + [0, 0, s[1]], sph - [0, 0, s[1]]])
    else:
        return None
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return P @ R.reshape(3, 3).T + m.geom_pos[g]


def _hull_parts(m: mujoco.MjModel, body: int):
    """The body's collision geoms: ([(hull points, scipy ConvexHull)], [exact spheres (centre, r)])."""
    from scipy.spatial import ConvexHull

    hulls, spheres = [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if m.geom_type[g] == _T.mjGEOM_SPHERE:
            spheres.append((m.geom_pos[g].astype(float).copy(), float(m.geom_size[g][0])))
            continue
        P = _geom_points(m, g)
        if P is not None and len(P) >= 4:
            hulls.append((P, ConvexHull(P)))
    return hulls, spheres


def _surface(hull, step: float, rng) -> np.ndarray:
    """Points on a convex hull's surface, ~step apart (area-weighted), and its vertices."""
    P = hull.points
    tri = P[hull.simplices]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = int(min(20000, max(200, area.sum() / step ** 2)))
    k = rng.choice(len(tri), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[k]
    S = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return np.vstack([S, P[hull.vertices]])


def _depth(hull, X: np.ndarray) -> np.ndarray:
    """Distance from each point to the hull's surface, positive inside."""
    E = hull.equations
    return -(X @ E[:, :3].T + E[:, 3]).max(1)


def fit_link_spheres(m: mujoco.MjModel, body: int, protrude: float = FIT_PROTRUDE, max_spheres: int = FIT_MAX,
                     seed: int = 0, how: str = "cover", ks: Optional[Sequence[int]] = None,
                     step: float = 0.003) -> List[Tuple[np.ndarray, float]]:
    """Spheres (centre in the body's frame, radius) for a link's collision geoms. Its sphere geoms are
    kept exactly; the convex parts (meshes, boxes, cylinders):
    - how "cover" (default, what the export uses): the surface points clustered (k-means) into k groups,
      one sphere per group around its centroid, just big enough to hold every point of the group: the
      geometry is covered (to the points' spacing) and the spheres stick out instead; the smallest k in
      FIT_KS whose spheres stick out <= `protrude` (else the largest).
    - how "inscribed": spheres inside the parts (radius = the centre's depth), picked greedily to cover the
      most surface points within FIT_TOL: no protrusion, the geometry sticks out instead.
    ks: the sphere counts tried (default FIT_KS, up to 64); step: the surface points' spacing (m)."""
    rng = np.random.default_rng(seed)
    hulls, exact = _hull_parts(m, body)
    out = [(c, r) for c, r in exact]
    if not hulls:
        return out
    P = np.vstack([_surface(h, step, rng) for _, h in hulls])
    if how == "inscribed":
        return out + _inscribed(hulls, P, FIT_TOL, max_spheres - len(exact))
    from scipy.cluster.vq import kmeans2

    n_pts = max(6000, 40 * max(ks or FIT_KS))
    if len(P) > n_pts:
        P = P[rng.choice(len(P), n_pts, replace=False)]
    best = None
    for k in (ks or FIT_KS):
        k = min(k, max_spheres - len(exact), len(P))
        C, lab = kmeans2(P, k, minit="++", seed=seed, iter=30)
        # every point to the sphere it costs least to hold (nearest centre), radius = the farthest one
        lab = np.argmin(np.linalg.norm(P[:, None, :] - C[None], axis=2), 1)
        sp = [(C[i], float(np.linalg.norm(P[lab == i] - C[i], axis=1).max())) for i in range(k) if (lab == i).any()]
        pro = _protrusion(hulls, exact, sp, rng)
        best = (sp, pro)
        if pro <= protrude:
            break
    return out + best[0]


def _inscribed(hulls, P, tol, n_max):
    C, R = [], []
    for pts, h in hulls:
        lo, hi = pts.min(0), pts.max(0)
        ext = hi - lo
        hstep = max(0.002, float(np.sort(ext)[0]) / 6, float(np.prod(ext)) ** (1 / 3) / 14)
        axes = [np.arange(lo[i] + hstep / 2, hi[i], hstep) for i in range(3)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        dep = _depth(h, G)
        keep = dep > 1e-3
        C.append(G[keep])
        R.append(dep[keep])
    C, R = np.vstack(C), np.concatenate(R)
    out = []
    if not len(C):
        return out
    cover = (np.linalg.norm(P[None, :, :] - C[:, None, :], axis=2) - R[:, None]) <= tol
    left = np.ones(len(P), bool)
    for _ in range(n_max):
        gain = (cover & left).sum(1)
        i = int(np.argmax(gain))
        if gain[i] == 0:
            break
        out.append((C[i].copy(), float(R[i])))
        left &= ~cover[i]
        if not left.any():
            break
    return out


def _protrusion(hulls, exact, spheres, rng, n: int = 200) -> float:
    """How far the spheres reach past the link's geoms (m): the deepest sphere-surface point outside every part."""
    pro = 0.0
    for c, r in spheres:
        v = rng.normal(size=(n, 3))
        S = c + r * v / np.linalg.norm(v, axis=1, keepdims=True)
        inside = np.full(len(S), -np.inf)
        for _, h in hulls:
            inside = np.maximum(inside, _depth(h, S))
        for ce, re in exact:
            inside = np.maximum(inside, re - np.linalg.norm(S - ce, axis=1))
        pro = max(pro, float(-inside.min()))
    return pro


def sphere_coverage(m: mujoco.MjModel, body: int, spheres: Sequence[Tuple[np.ndarray, float]],
                    step: float = SURF_STEP, seed: int = 1) -> Dict:
    """How well spheres cover a link's collision geoms (fresh surface points, `step` apart): the largest
    distance a surface point lies outside every sphere (under-coverage, m), its 99th percentile, and how far
    the spheres reach past the geoms (protrusion: the largest sphere surface point outside every part)."""
    rng = np.random.default_rng(seed)
    hulls, exact = _hull_parts(m, body)
    P = [_surface(h, step, rng) for _, h in hulls]
    for c, r in exact:  # the exact spheres' own surface
        v = rng.normal(size=(400, 3))
        P.append(c + r * v / np.linalg.norm(v, axis=1, keepdims=True))
    if not P or not spheres:
        return {"n": len(spheres), "under_max_m": None}
    P = np.vstack(P)
    C = np.array([c for c, _ in spheres])
    R = np.array([r for _, r in spheres])
    out_by = (np.linalg.norm(P[:, None, :] - C[None], axis=2) - R[None]).min(1)
    pro = _protrusion(hulls, exact, spheres, rng)
    return {"n": len(spheres), "under_max_m": round(float(max(out_by.max(), 0.0)), 5),
            "under_p99_m": round(float(max(np.percentile(out_by, 99), 0.0)), 5),
            "protrusion_max_m": round(pro, 5), "points": int(len(P))}


def robot_spheres(m: mujoco.MjModel, protrude: float = FIT_PROTRUDE, how: str = "cover",
                  report: bool = True) -> Tuple[Dict, Dict]:
    """Every robot link with collision geoms -> spheres (link frame), and per link the coverage report.
    Arm links (all-sphere in the twin) keep the twin's spheres; the rest are fitted."""
    links: Dict[str, List[Dict]] = {}
    cov: Dict[str, Dict] = {}
    for b in range(m.nbody):
        name = m.body(b).name
        if not name.startswith(ROBOT_PREFIXES):
            continue
        if not any(m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]) for g in range(m.ngeom)):
            continue
        sp = fit_link_spheres(m, b, protrude=protrude, how=how)
        links[name] = [{"center": [round(float(x), 5) for x in c], "radius": round(float(r), 5)} for c, r in sp]
        if report:
            cov[name] = sphere_coverage(m, b, sp)
            cov[name]["twin_geoms"] = sorted({_T(m.geom_type[g]).name[7:].lower() for g in range(m.ngeom)
                                              if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])})
    return links, cov


# --- robot config ------------------------------------------------------------------------------------------------
def _mimics(m: mujoco.MjModel, driver: str, q: float) -> Dict[str, float]:
    """The driver joint at q and every joint linked to it by a JOINT equality (the OmniPicker linkage)."""
    jd = m.joint(driver).id
    out = {driver: float(q)}
    ref = float(m.qpos0[m.jnt_qposadr[jd]])
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] == jd:
            j1 = int(m.eq_obj1id[e])
            c = m.eq_data[e]
            out[m.joint(j1).name] = float(m.qpos0[m.jnt_qposadr[j1]] + c[0] + c[1] * (q - ref))
    return out


def gripper_q(profile, arm: str, width_m: float) -> float:
    """The driver joint's position for a fingertip gap (the profile's m_per_unit; clamped to its range)."""
    ee = profile.end_effectors[profile.arms[arm].end_effector]
    lo, hi = sorted((ee.open_command, ee.closed_command))
    return float(min(max(width_m / ee.m_per_unit, lo), hi))


def robot_config(m: mujoco.MjModel, profile, arm: str, urdf: str, spheres: Dict, buffers: Dict[str, float],
                 locked: Dict[str, float], torso: bool = False, retract: Optional[Dict[str, float]] = None) -> Dict:
    """cuRobo robot_cfg for planning `arm` (7 joints; + the torso's 5 when `torso`), every other joint locked
    at `locked` (rad; the gripper's linkage included)."""
    cs = list(profile.arms[arm].joints) + (list(profile.groups.get("body", [])) if torso else [])
    lim = {j: [round(v, 6) for v in profile.safe_range(j)] for j in cs}
    s = "r" if arm == "right" else "l"
    coll = list(spheres)
    ignore = _self_ignore(m, coll)
    vmax = float(profile.control.max_joint_vel_rad_s)
    return {"robot_cfg": {"kinematics": {
        "urdf_path": urdf, "asset_root_path": str(Path(urdf).parent), "base_link": "base_link",
        "ee_link": f"gripper_{s}_base_link",
        "collision_link_names": coll, "collision_spheres": spheres,
        "collision_sphere_buffer": {k: round(float(v), 5) for k, v in buffers.items()},
        "self_collision_ignore": ignore, "self_collision_buffer": {k: 0.0 for k in coll},
        "lock_joints": {k: round(float(v), 6) for k, v in locked.items() if k not in cs},
        "cspace": {"joint_names": cs, "retract_config": [round(float((retract or {}).get(j, sum(lim[j]) / 2)), 6) for j in cs],
                   "null_space_weight": [1.0] * len(cs), "cspace_distance_weight": [1.0] * len(cs),
                   "max_jerk": 50.0, "max_acceleration": 3.0, "velocity_scale": 1.0,
                   "position_limits": lim, "velocity_limits": {j: vmax for j in cs}}}},
        "_roplay": {"arm": arm, "torso": torso, "velocity_cap_rad_s": vmax,
                    "gate_gaps_m": _gate_gaps(), "note": "joint limits = profile safe ranges; locked joints at the leg start"}}


def _gate_gaps() -> Dict[str, float]:
    from roplay.sim import gate as G

    return {"world": G.REHEARSE_GAP, "self": G.SELF_GAP, "unseen": G.UNSEEN_GAP}


def _self_ignore(m: mujoco.MjModel, links: Sequence[str]) -> Dict[str, List[str]]:
    """Pairs the gate never checks for self-collision: anything but an arm / gripper vs the torso, head,
    base or the other arm (using the gate's collision roles and bits), plus parent-child links."""
    from roplay.sim.g2_model import collision_geometry
    from roplay.sim.gate import _BITS, _ROLE_CLASS, _WORLD

    roles = collision_geometry(m).roles
    k = {n: _ROLE_CLASS.get(roles.get(n), _WORLD) for n in links}
    out: Dict[str, List[str]] = {}
    for i, a in enumerate(links):
        for b in links[i + 1:]:
            ka, kb = k[a], k[b]
            checked = bool((_BITS[ka][0] & _BITS[kb][1]) or (_BITS[kb][0] & _BITS[ka][1]))
            pa, pb = m.body(a), m.body(b)
            if not checked or pa.parentid == pb.id or pb.parentid == pa.id:
                out.setdefault(a, []).append(b)
    return out


# --- world config ------------------------------------------------------------------------------------------------
def _pose(T: np.ndarray) -> List[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, T[:3, :3].ravel())
    return [round(float(v), 6) for v in (*T[:3, 3], *q)]


def _T_of(pos, mat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(mat).reshape(3, 3)
    T[:3, 3] = pos
    return T


def world_config(m: mujoco.MjModel, d: mujoco.MjData, out_dir: Path, keepout=None) -> Tuple[Dict, Dict]:
    """The gate's world geoms (and unseen space) in base_link's frame: cuRobo world dict + a note."""
    from roplay.sim.g2_model import collision_geometry

    roles = collision_geometry(m).roles
    w = _geoms_world(m, d, out_dir, lambda bname: bname not in roles)
    Tb_inv = np.linalg.inv(_T_of(d.body("base_link").xpos, d.body("base_link").xmat))
    return _with_keepout(w, out_dir, keepout, Tb_inv)


def locked_links_world(m: mujoco.MjModel, d: mujoco.MjData, out_dir: Path, moving: Sequence[str],
                       erode: Optional[float] = None) -> Dict:
    """The robot's links that don't move in a plan (torso, head, base, the other arm, at d's pose) as world
    geometry (no sphere fit): cuRobo can then check the planned arm against them as against the table.

    cuRobo's world gap is one number (REHEARSE_GAP, 20 mm) where the gate holds arm vs torso / head / the
    other arm to SELF_GAP (8 mm). erode (default REHEARSE_GAP - SELF_GAP): each locked geom is exported as
    its convex hull shrunk so that no point of the twin's hull lies farther than `erode` from the shrunk
    one (directed Hausdorff distance, measured at the hull's vertices; `erode_hull`): a sphere >= 20 mm
    from the shrunk hull is then >= 8 mm from the twin's (distance to a convex set is 1-Lipschitz in the
    set's Hausdorff distance). Spheres shrink by their radius (exact). erode=0: the twin's geoms as they are."""
    from roplay.sim import gate as G

    mv = tuple(moving)
    sel = lambda b: b.startswith(ROBOT_PREFIXES) and not b.startswith(mv)  # noqa: E731
    e = G.REHEARSE_GAP - G.SELF_GAP if erode is None else float(erode)
    if e <= 0:
        return _geoms_world(m, d, out_dir, sel, prefix="robot_")
    out_dir = Path(out_dir)
    (out_dir / "meshes").mkdir(parents=True, exist_ok=True)
    Tb_inv = np.linalg.inv(_T_of(d.body("base_link").xpos, d.body("base_link").xmat))
    w: Dict[str, Dict] = {"capsule": {}, "mesh": {}}
    worst = 0.0
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == _T.mjGEOM_PLANE:
            continue
        b = int(m.geom_bodyid[g])
        bname = m.body(b).name
        if not sel(bname):
            continue
        name = "robot_" + (m.geom(g).name or f"{bname}_g{g}")
        Tb = Tb_inv @ _T_of(d.xpos[b], d.xmat[b])  # the body in base_link's frame
        if m.geom_type[g] == _T.mjGEOM_SPHERE:
            r = float(m.geom_size[g][0])
            c = Tb[:3, :3] @ m.geom_pos[g] + Tb[:3, 3]
            w["capsule"][name] = _capsule(c, max(r - e, 0.001))
            continue
        P = _geom_points(m, g)
        if P is None:
            continue
        V, F, H = erode_hull(P, e)  # (a mesh geom: its hull is what MuJoCo, so the gate, collides)
        worst = max(worst, H)
        if V is None:
            continue
        V = V @ Tb[:3, :3].T + Tb[:3, 3]
        f = out_dir / "meshes" / f"{name}_e{int(round(e * 1e3))}.obj"
        f.write_text("".join(f"v {a:.6f} {b_:.6f} {c:.6f}\n" for a, b_, c in V)
                     + "".join(f"f {a + 1} {b_ + 1} {c + 1}\n" for a, b_, c in F))
        w["mesh"][name] = {"file_path": f"meshes/{f.name}", "pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}
    w = {k: v for k, v in w.items() if v}
    w["_note"] = {"erode_m": e, "worst_hausdorff_m": round(worst, 5)}
    return w


def _capsule(c, r: float) -> Dict:
    """A sphere as cuRobo v0.9 can load it: v0.9's scene loader skips `sphere` obstacles (only cuboids,
    capsules, cylinders, meshes and voxels reach the collision checker), so a capsule of (almost) no length."""
    return {"radius": round(float(r), 6), "base": [0.0, 0.0, -1e-4], "tip": [0.0, 0.0, 1e-4],
            "pose": [round(float(x), 6) for x in c] + [1.0, 0.0, 0.0, 0.0]}


def erode_hull(P: np.ndarray, e: float, iters: int = 14):
    """The convex hull of points P shrunk so that every point of the hull lies within `e` of the shrunk one
    (directed Hausdorff distance <= e): its faces moved inward by the largest delta in [0, e] for which that
    holds (delta = e on flat faces; less where sharp edges and corners stick out). Returns (vertices, faces,
    achieved Hausdorff distance), (None, None, 0) for a hull too thin to keep any interior."""
    import trimesh
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    h = ConvexHull(P)
    E = h.equations  # n.x + c <= 0 inside, |n| = 1
    Pv = P[h.vertices]

    def shrunk(delta):
        A = E.copy()
        A[:, 3] += delta
        # Chebyshev centre: max r s.t. n.x + c + delta + r <= 0
        res = linprog([0, 0, 0, -1], A_ub=np.c_[A[:, :3], np.ones(len(A))], b_ub=-A[:, 3],
                      bounds=[(None, None)] * 3 + [(0, None)], method="highs")
        if not res.success or res.x[3] < 1e-4:
            return None
        hs = HalfspaceIntersection(A, res.x[:3])
        hh = ConvexHull(hs.intersections)
        V = hs.intersections[hh.vertices]
        hh = ConvexHull(V)
        tm = trimesh.Trimesh(hh.points, hh.simplices, process=True)
        tm.fix_normals()
        _, dist, _ = trimesh.proximity.closest_point(tm, Pv)
        return np.asarray(tm.vertices), np.asarray(tm.faces), float(dist.max())

    lo, hi, best = 0.0, e, None
    s = shrunk(e)
    if s is not None and s[2] <= e + 1e-6:
        return s
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = shrunk(mid)
        if s is not None and s[2] <= e + 1e-6:
            lo, best = mid, s
        else:
            hi = mid
    if best is None:  # (nothing shrinks within e: keep the hull itself)
        tm = trimesh.Trimesh(*_hull_vf(P), process=True)
        return np.asarray(tm.vertices), np.asarray(tm.faces), 0.0
    return best


def _hull_vf(P):
    from scipy.spatial import ConvexHull

    h = ConvexHull(P)
    return h.points, h.simplices


def _geoms_world(m, d, out_dir, select, prefix: str = "") -> Dict:
    out_dir = Path(out_dir)
    (out_dir / "meshes").mkdir(parents=True, exist_ok=True)
    Tb_inv = np.linalg.inv(_T_of(d.body("base_link").xpos, d.body("base_link").xmat))
    w: Dict[str, Dict] = {"cuboid": {}, "cylinder": {}, "capsule": {}, "mesh": {}}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == _T.mjGEOM_PLANE:
            continue
        bname = m.body(m.geom_bodyid[g]).name
        if not select(bname) or m.geom(g).name == "floor":
            continue
        name = prefix + (m.geom(g).name or f"{bname}_g{g}")
        T = Tb_inv @ _T_of(d.geom_xpos[g], d.geom_xmat[g])
        s, t = m.geom_size[g], m.geom_type[g]
        if t == _T.mjGEOM_BOX:
            w["cuboid"][name] = {"dims": [round(2 * float(x), 6) for x in s[:3]], "pose": _pose(T)}
        elif t == _T.mjGEOM_CYLINDER:
            w["cylinder"][name] = {"radius": round(float(s[0]), 6), "height": round(2 * float(s[1]), 6), "pose": _pose(T)}
        elif t == _T.mjGEOM_SPHERE:  # (v0.9 skips `sphere` obstacles: a capsule of no length)
            w["capsule"][name] = _capsule(T[:3, 3], float(s[0]))
        elif t == _T.mjGEOM_CAPSULE:
            w["capsule"][name] = {"radius": round(float(s[0]), 6), "base": [0.0, 0.0, -round(float(s[1]), 6)],
                                  "tip": [0.0, 0.0, round(float(s[1]), 6)], "pose": _pose(T)}
        elif t == _T.mjGEOM_MESH:
            k = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            F = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
            f = out_dir / "meshes" / f"{name}.obj"
            f.write_text("".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in V)
                         + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
            w["mesh"][name] = {"file_path": f"meshes/{name}.obj", "pose": _pose(T)}
        else:
            w.setdefault("unsupported", {})[name] = int(t)
    return {k: v for k, v in w.items() if v}


def _with_keepout(w: Dict, out_dir, keepout, Tb_inv) -> Tuple[Dict, Dict]:
    out_dir = Path(out_dir)
    w.setdefault("cuboid", {})
    note = {k: len(v) for k, v in w.items()}
    if keepout is not None:
        from roplay.perception.eyes.obstacles import merge_boxes

        boxes = merge_boxes(keepout.unseen)
        lo, res = np.asarray(keepout.lo, float), float(keepout.res)
        for n, (i0, j0, k0, i1, j1, k1) in enumerate(boxes):
            a = lo + np.array([i0, j0, k0]) * res
            b = lo + np.array([i1, j1, k1]) * res
            T = Tb_inv @ _T_of((a + b) / 2, np.eye(3))
            w["cuboid"][f"unseen_{n}"] = {"dims": [round(float(x), 4) for x in b - a], "pose": _pose(T)}
        np.savez_compressed(out_dir / "keepout.npz", unseen=keepout.unseen, lo=lo, res=res,
                            T_floor_to_base=Tb_inv)
        note["unseen_cuboids"] = len(boxes)
        note["unseen_m3"] = keepout.note.get("unseen_m3")
    return {k: v for k, v in w.items() if v}, note


# --- one look ----------------------------------------------------------------------------------------------------
def _width_of(m: mujoco.MjModel, qpos: np.ndarray, profile, arm: str) -> float:
    ee = profile.end_effectors[profile.arms[arm].end_effector]
    return float(qpos[m.jnt_qposadr[m.joint(ee.joint).id]] * ee.m_per_unit)


def export_look(scene_yaml, item: str, joints: Optional[Dict[str, float]], arm: str, out_dir,
                protrude: float = FIT_PROTRUDE, rehearsal: Optional[Dict] = None) -> Dict:
    """Rehearse the look with split="carry" (its free-space legs recorded), then write robot_*.yml,
    world.yml, legs.json and spheres.json to out_dir. Returns a summary."""
    import yaml

    from roplay.sim.g2_model import OUT_DIR
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meas = load(scene_yaml)
    if joints is None:
        joints = dict(meas.views[0].joints)
    legs: List = []
    model = {}

    def capture(leg):  # the planner hook: keep every leg, supply none (the skills' own paths stand)
        legs.append(leg)
        return None

    import time

    import roplay.sim.split as S

    orig = S.SplitRun.__init__

    def init(self, robot, *a, **k):
        orig(self, robot, *a, **k)
        model["m"], model["profile"], model["q_start"] = robot.m, robot.profile, robot.d.qpos.copy()
        legs.clear()  # (a new try: only the last try's legs)

    S.SplitRun.__init__ = init
    try:
        t0 = time.perf_counter()
        out = rehearse_grips(meas, item, joints, arms=[arm], record=False, prior=False, split="carry", planner=capture,
                             **(rehearsal or {}))
        wall = time.perf_counter() - t0
    finally:
        S.SplitRun.__init__ = orig
    m, P = model["m"], model["profile"]
    # the world at the look (items where they were before the pick)
    from roplay.sim.rehearse import _keepout
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    r0 = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    world, wnote = world_config(r0.m, r0.d, out_dir, keepout=_keepout(meas, r0))
    (out_dir / "world.yml").write_text(yaml.safe_dump(world, sort_keys=False))
    spheres, cov = robot_spheres(m, protrude=protrude)
    buffers = {k: (v.get("under_max_m") or 0.0) for k, v in cov.items()}
    (out_dir / "spheres.json").write_text(json.dumps({"protrude_m": protrude, "spheres": spheres, "coverage": cov}, indent=1))
    urdf = str((OUT_DIR / "g2.urdf").resolve())
    rows = []
    for k, leg in enumerate(legs):
        width = _width_of(m, leg.qpos0, P, arm)
        locked = {}
        for j in list(P.joints):
            locked[j] = float(leg.qpos0[m.jnt_qposadr[m.joint(j).id]])
        for a2 in P.arms:
            w2 = width if a2 == arm else _width_of(m, leg.qpos0, P, a2)
            locked.update(_mimics(m, P.end_effectors[P.arms[a2].end_effector].joint, gripper_q(P, a2, w2)))
        d0 = mujoco.MjData(m)
        d0.qpos[:] = leg.qpos0
        mujoco.mj_kinematics(m, d0)
        s_ = "r" if arm == "right" else "l"
        moving = [f"arm_{s_}_link{i}" for i in range(1, 8)] + [f"gripper_{s_}_"]
        wr = f"world_locked_{k}.yml"
        wlk = locked_links_world(m, d0, out_dir, moving)
        wlk.pop("_note", None)
        (out_dir / wr).write_text(yaml.safe_dump(wlk, sort_keys=False))
        rf = f"robot_{arm}_w{int(round(width * 1000)):03d}mm.yml"
        if not (out_dir / rf).exists():
            (out_dir / rf).write_text(yaml.safe_dump(robot_config(m, P, arm, urdf, spheres, buffers, locked), sort_keys=False))
        cs = list(P.arms[arm].joints)
        held = None
        if leg.held is not None:
            from roplay.sim.gate_traj import hand_body

            d = mujoco.MjData(m)
            d.qpos[:] = leg.qpos0
            mujoco.mj_kinematics(m, d)
            hb, ib = hand_body(m, leg.held[1], P), m.body(leg.held[0]).id
            T = np.linalg.inv(_T_of(d.xpos[hb], d.xmat[hb])) @ _T_of(d.xpos[ib], d.xmat[ib])
            geoms = [{"type": _T(m.geom_type[g]).name[7:].lower(), "size": [round(float(x), 5) for x in m.geom_size[g]],
                      "pose_in_item": _pose(_T_of(m.geom_pos[g], _quat_mat(m.geom_quat[g])))}
                     for g in range(m.ngeom) if m.geom_bodyid[g] == ib and (m.geom_contype[g] or m.geom_conaffinity[g])]
            held = {"item": leg.held[0], "arm": leg.held[1], "link": m.body(hb).name, "pose_in_link": _pose(T), "geoms": geoms}
        rows.append({"k": k, "stage": leg.stage, "arm": arm, "robot_cfg": rf, "width_m": round(width, 4),
                     "world_locked": wr, "moving_links": moving,
                     "start": {j: leg.samples[0][1][j] for j in cs}, "goal": {j: leg.samples[-1][1][j] for j in cs},
                     "held": held, "duration_s": round(leg.samples[-1][0] - leg.samples[0][0], 3),
                     "skills_path": {"t": [round(s[0] - leg.samples[0][0], 4) for s in leg.samples],
                                     "q": [[round(s[1][j], 6) for j in cs] for s in leg.samples],
                                     "stage": [s[2] for s in leg.samples], "joint_names": cs},
                     "skills_gate": {"ok": leg.check.get("ok"), "violations": leg.check.get("violations")},
                     "phase": leg.phase, "qpos0": [float(x) for x in leg.qpos0]})
    # today's verdict: the stepped rehearsal's (the legs above come from split="carry", whose rigid carry can
    # pass a grip that slips in physics: cube_right_1641)
    t0 = time.perf_counter()
    today = rehearse_grips(meas, item, joints, arms=[arm], record=False, prior=False, split=False, **(rehearsal or {}))
    summary = {"scene": str(scene_yaml), "item": item, "arm": arm, "rehearsal_ok": today.get("ok"), "why": today.get("why"),
               "grip": ((today.get("pick") or {}).get("data") or {}).get("grip"),
               "rehearsal_wall_s": round(time.perf_counter() - t0, 2),
               "split_carry": {"ok": out.get("ok"), "why": out.get("why"), "wall_s": round(wall, 2),
                               "grip": ((out.get("pick") or {}).get("data") or {}).get("grip")},
               "tries": today.get("tries"), "legs": len(rows), "world": wnote, "start_joints": joints,
               "keepout_note": (out.get("physics") or {}).get("obstacles")}
    (out_dir / "legs.json").write_text(json.dumps({"summary": summary, "legs": rows,
                                                   "start_qpos": [float(x) for x in model["q_start"]]}))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return {**summary, "coverage": cov}


def refit_spheres(out_dir, protrude: float, max_spheres: int, prefixes: Sequence[str] = ("gripper_",),
                  suffixes: Sequence[str] = ("",), ks: Optional[Sequence[int]] = None,
                  step: float = 0.003) -> Tuple[Dict, Dict]:
    """A coarser (or finer) covering fit for some links of an exported look (default: the grippers, ~250 of
    an arm's ~265 spheres): (spheres, buffers) for those links, fitted with `protrude` / `max_spheres` and
    each link's buffer = its new under-coverage (so the spheres still cover the twin). Cached in
    out_dir/spheres_p<mm>_n<max>.json. Fewer spheres = faster plans; more protrusion = a more cautious plan."""
    out_dir = Path(out_dir)
    tag = "" if ks is None and tuple(suffixes) == ("",) else \
        f"_{'-'.join(s.strip('_') for s in suffixes)}_k{'-'.join(map(str, ks or FIT_KS[-1:]))}_s{step * 1e4:.0f}"
    f = out_dir / f"spheres_p{int(round(protrude * 1e3))}_n{max_spheres}{tag}.json"
    if f.exists():
        z = json.loads(f.read_text())
        return z["spheres"], z["buffers"]
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    s = json.loads((out_dir / "legs.json").read_text())["summary"]
    m = SimRobot(scene=to_scene(load(s["scene"])), start_joints=s["start_joints"], sensor_noise=False).m
    sp, buf, cov = {}, {}, {}
    for b in range(m.nbody):
        name = m.body(b).name
        if not name.startswith(tuple(prefixes)) or not name.endswith(tuple(suffixes)):
            continue
        if not any(m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]) for g in range(m.ngeom)):
            continue
        S = fit_link_spheres(m, b, protrude=protrude, max_spheres=max_spheres, ks=ks, step=step)
        sp[name] = [{"center": [round(float(x), 5) for x in c], "radius": round(float(r), 5)} for c, r in S]
        cov[name] = sphere_coverage(m, b, S)
        buf[name] = cov[name].get("under_max_m") or 0.0
    f.write_text(json.dumps({"protrude_m": protrude, "max_spheres": max_spheres, "spheres": sp, "buffers": buf,
                             "coverage": cov}, indent=1))
    return sp, buf


def relock(out_dir, erode: Optional[float] = None) -> Dict:
    """Rewrite an exported look's world_locked_<k>.yml (each leg's locked links, at the leg's start state
    qpos0 from legs.json) with `erode` (locked_links_world), without rehearsing again; and world.yml's
    sphere / capsule geoms in the form v0.9 loads. Returns {leg k: the note (erode, worst Hausdorff)}."""
    import yaml

    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    out_dir = Path(out_dir)
    L = json.loads((out_dir / "legs.json").read_text())
    s = L["summary"]
    r = SimRobot(scene=to_scene(load(s["scene"])), start_joints=s["start_joints"], sensor_noise=False)
    m = r.m
    notes = {}
    for leg in L["legs"]:
        if len(leg["qpos0"]) != m.nq:
            raise ValueError(f"{out_dir}: leg {leg['k']} qpos0 has {len(leg['qpos0'])} values, the model nq {m.nq}")
        d0 = mujoco.MjData(m)
        d0.qpos[:] = leg["qpos0"]
        mujoco.mj_kinematics(m, d0)
        w = locked_links_world(m, d0, out_dir, leg["moving_links"], erode=erode)
        notes[leg["k"]] = w.pop("_note", None)
        (out_dir / leg["world_locked"]).write_text(yaml.safe_dump(w, sort_keys=False))
    wf = out_dir / "world.yml"
    W = yaml.safe_load(wf.read_text())
    for n, v in (W.pop("sphere", None) or {}).items():
        W.setdefault("capsule", {})[n] = _capsule(v.get("position") or v["pose"][:3], v["radius"])
    wf.write_text(yaml.safe_dump(W, sort_keys=False))
    return notes


def held_item_spheres(held: Dict, gap: float, cell: float = 0.035) -> List[Dict]:
    """Spheres for a held item (legs.json's `held`: its geoms in the item frame, the item in the hand link's
    frame), in the hand link's frame, for cuRobo to carry with the link. Each geom's bounding box is cut into
    cells of at most `cell`. Each cell gets a sphere at its centre whose radius is the cell's half-diagonal
    R (it covers the cell) minus `gap` (at least 1 mm). Every point of the item is then within `gap` of a
    sphere: cuRobo keeping `gap` (its world gap) from the world means the real item keeps >= 0 mm, which is
    what the gate asks of a held item (no contact)."""
    T_li = _T_of(held["pose_in_link"][:3], _quat_mat(held["pose_in_link"][3:]))
    out = []
    for g in held["geoms"]:
        s = list(g["size"])
        half = {"box": s[:3], "ellipsoid": s[:3], "sphere": [s[0]] * 3, "cylinder": [s[0], s[0], s[1]],
                "capsule": [s[0], s[0], s[1] + s[0]]}.get(g["type"])
        if half is None:
            raise ValueError(f"held item geom type {g['type']} has no sphere cover")
        T_lg = T_li @ _T_of(g["pose_in_item"][:3], _quat_mat(g["pose_in_item"][3:]))
        n = [max(1, int(np.ceil(2 * h / cell))) for h in half]
        c = [2 * h / k for h, k in zip(half, n)]
        R = 0.5 * float(np.linalg.norm(c))
        r = max(0.001, R - gap)
        for i in range(n[0]):
            for j in range(n[1]):
                for k in range(n[2]):
                    p = np.array([-half[0] + (i + 0.5) * c[0], -half[1] + (j + 0.5) * c[1], -half[2] + (k + 0.5) * c[2]])
                    out.append({"center": [round(float(v), 5) for v in (T_lg[:3, :3] @ p + T_lg[:3, 3])],
                                "radius": round(r, 5)})
    return out


def _quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


__all__: List[str] = ["export_look", "fit_link_spheres", "sphere_coverage", "robot_spheres", "robot_config",
                      "world_config", "gripper_q", "locked_links_world", "erode_hull", "relock", "held_item_spheres"]
