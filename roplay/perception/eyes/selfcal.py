"""Head camera self-calibration check: the robot's own arms are the ruler.

In every head look the camera sees the robot's forearms and grippers, and forward kinematics at the
logged joints says where they really are. So:

1. depth vs model (`fit_depth`): the depth points on the arms are registered to the arm model's
   surface (robust point-to-plane ICP). The rigid correction is the head *depth* camera's pose error
   (URDF head mount + head/body joints + the profile mount), in the camera's optical frame; an
   optional range scale tells a depth scale error apart.
2. depth vs colour (`fit_registration`): depth edges (from the depth image, through the profile's
   depth->colour mount) against the colour image's edges: a pixel shift between the two cameras,
   split into a constant part (a rotation) and a part that grows with 1/range (a translation, e.g.
   the 24 mm depth<->colour baseline).
3. model vs colour (`fit_colour`): the arm model's silhouette in the colour image against its edges:
   the colour camera's own pose error, as a pixel shift.

    rep = check_look(load_head_frames(path))          # numbers for one look
    calib = HeadCalib.load(path)                      # an optional correction the eyes can apply
    T_d = calib.apply("head_depth", T_d)

How the depth image is read comes from the profile (head_depth `registered_to_color`: true since
2026-12-04, the finding of this check). A HeadCalib adds small pose corrections on top, or forces
one reading for an A/B (ROPLAY_HEAD_CALIB or `build_scene(..., calib=...)`); none is applied by
default. scripts/eyes_selfcal.py runs it on looks.

Caveat: the arm model is the reference, so arm FK error (joint offsets, link sag, covers the model
lacks) reads as camera error. Both arms and several poses averaging out is what makes it a camera
number; the per-body residuals say when one arm disagrees.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from roplay.perception.camera import DepthReading, image_camera, project

# bodies the head camera sees and the model knows well: forearm, wrist, gripper body. The upper arm
# (link1-2) sits beside/behind the head; fingers only when their joint is read (else they're swept).
ARM_BODIES = re.compile(r"^(arm_[lr]_link[3-7]|gripper_[lr]_(base|camera)_link)$")
FINGER_BODIES = re.compile(r"^gripper_[lr]_(inner|outer)_link\d$")
MAX_RANGE = 1.3  # m: arm points are within ~1 m
GATES = (0.030, 0.020, 0.012, 0.008)  # m: ICP correspondence gates, coarse to fine
TUKEY = 0.010  # m: robust weight cut-off


def _hat(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + _hat(w)
    K = _hat(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _log(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def correction(t_mm: Sequence[float], r_deg: Sequence[float]) -> np.ndarray:
    """4x4 dT (camera frame): the corrected camera pose is T @ dT."""
    dT = np.eye(4)
    dT[:3, :3] = _exp(np.deg2rad(np.asarray(r_deg, float)))
    dT[:3, 3] = np.asarray(t_mm, float) / 1000
    return dT


# --- the optional calibration ----------------------------------------------------------------------
@dataclass
class HeadCalib:
    """How to read the head depth image, and small corrections to the head cameras' poses (optical
    frame: x right, y down, z forward). The default (no corrections, depth_registered None) = the
    profile's chain as it is.

    depth_registered: None follows the profile's `registered_to_color` (the G2 head: True, the depth
    image is aligned to the colour image, so pixel (u, v) of the depth image is pixel (u, v) of the
    colour image: unprojected with the colour camera's pose, intrinsics and lens). True / False force
    one reading (False: the depth sensor's own intrinsics + the 24 mm depth->colour mount, the chain
    before 2026-12-04, kept for A/B)."""

    depth_registered: Optional[bool] = None
    depth_t_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    depth_r_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    color_t_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    color_r_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    depth_scale: float = 1.0  # multiplies depth ranges
    note: str = ""

    def apply(self, name: str, T: np.ndarray) -> np.ndarray:
        if name == "head_depth":
            return T @ correction(self.depth_t_mm, self.depth_r_deg)
        if name == "head_color":
            return T @ correction(self.color_t_mm, self.color_r_deg)
        return T

    def registered(self, profile) -> bool:
        """Whether the depth image is read on the colour camera's grid under this calibration."""
        if self.depth_registered is not None:
            return bool(self.depth_registered)
        return image_camera(profile, "head_depth") != "head_depth"

    def describe(self, profile) -> Dict:
        """What was used, for a look's record: the reading and any corrections."""
        out: Dict = dict(registered=self.registered(profile),
                         source="profile" if self.depth_registered is None else "calib")
        if not self.no_corrections:
            out.update(depth_t_mm=list(self.depth_t_mm), depth_r_deg=list(self.depth_r_deg),
                       color_t_mm=list(self.color_t_mm), color_r_deg=list(self.color_r_deg), depth_scale=self.depth_scale)
        return out

    @property
    def no_corrections(self) -> bool:
        return (self.depth_scale == 1.0
                and not any(tuple(self.depth_t_mm) + tuple(self.depth_r_deg) + tuple(self.color_t_mm) + tuple(self.color_r_deg)))

    @property
    def identity(self) -> bool:
        """The profile's chain as it is (no forced reading, no corrections)."""
        return (self.depth_registered is None and self.depth_scale == 1.0
                and not any(tuple(self.depth_t_mm) + tuple(self.depth_r_deg) + tuple(self.color_t_mm) + tuple(self.color_r_deg)))

    @classmethod
    def load(cls, path: str | Path) -> "HeadCalib":
        d = json.loads(Path(path).read_text())
        d = d.get("calib", d)
        keys = cls.__dataclass_fields__
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in keys})

    def save(self, path: str | Path, **extra) -> None:
        Path(path).write_text(json.dumps({"calib": asdict(self), **extra}, indent=1))

    @classmethod
    def for_robot(cls, profile: str) -> Tuple[Optional["HeadCalib"], str]:
        """The robot's own head calibration and where it came from: ROPLAY_HEAD_CALIB=<file> if set
        ("env"), else configs/robots/<profile>_head_calib.json if there ("file"), else (None, "")."""
        c = cls.from_env()
        if c is not None:
            return c, "env"
        from roplay.embodiment.profile import REPO_ROOT

        f = REPO_ROOT / "configs" / "robots" / f"{profile}_head_calib.json"
        return (cls.load(f), "file") if f.exists() else (None, "")

    @classmethod
    def from_env(cls) -> Optional["HeadCalib"]:
        """ROPLAY_HEAD_CALIB=<file>: small pose corrections (or a forced reading, for A/B) the eyes
        apply on top of the profile (unset: the profile as it is; the profile says how the depth
        image is read)."""
        p = os.environ.get("ROPLAY_HEAD_CALIB")
        return cls.load(p) if p else None


DepthCamera = DepthReading  # what the depth image's pixels mean (roplay.perception.camera)


def head_cameras(R, joints: Mapping[str, float], calib: Optional[HeadCalib] = None) -> Tuple[DepthReading, np.ndarray]:
    """(the depth image as the eyes should read it, the colour camera pose), floor frame, for a `_Robot`.
    The reading follows the profile (`registered_to_color`) unless `calib.depth_registered` says
    otherwise (an A/B test of the two readings)."""
    cd = R.P.cameras["head_depth"]
    calib = calib or HeadCalib()
    T_c = calib.apply("head_color", R.to_floor(R.geo.pose("head_color", joints)))
    scale = (cd.depth_scale_m or 0.001) * calib.depth_scale
    registered = calib.registered(R.P)
    img = "head_color" if registered else "head_depth"
    s = R.P.cameras[img]
    # registered: the colour camera's pose before its own correction, then the depth correction on top
    T_d = calib.apply("head_depth", R.to_floor(R.geo.pose(img, joints)))
    return DepthReading(T_d, tuple(s.intrinsics), tuple(s.distortion) if (registered and s.distortion) else None, scale,
                        registered=registered), T_c


# --- the reference: the arm model's surface ---------------------------------------------------------
class ArmModel:
    """Visual-mesh surface samples (with normals) of the arm bodies, posed by FK."""

    def __init__(self, m: mujoco.MjModel, step: float = 0.003):
        self.m, self.d = m, mujoco.MjData(m)
        self.local: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        rng = np.random.default_rng(0)
        for b in range(1, m.nbody):
            name = m.body(b).name
            if not (ARM_BODIES.match(name) or FINGER_BODIES.match(name)):
                continue
            P, N = [], []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] != 0:
                    continue  # visual meshes only (the collision hulls are coarse)
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
                a, bb, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
                cr = np.cross(bb - a, c - a)
                area = 0.5 * np.linalg.norm(cr, axis=1)
                if area.sum() <= 0:
                    continue
                n = int(min(150000, max(200, area.sum() / step ** 2 * 2)))
                tri = rng.choice(len(f), n, p=area / area.sum())
                r1, r2 = rng.random(n), rng.random(n)
                s = np.sqrt(r1)
                p = (1 - s)[:, None] * a[tri] + (s * (1 - r2))[:, None] * bb[tri] + (s * r2)[:, None] * c[tri]
                nn = cr[tri] / np.maximum(1e-12, np.linalg.norm(cr[tri], axis=1, keepdims=True))
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                R = R.reshape(3, 3)
                P.append(p @ R.T + m.geom_pos[g])
                N.append(nn @ R.T)
            if P:
                self.local[b] = (np.concatenate(P), np.concatenate(N))

    def surface(self, joints: Mapping[str, float], fingers: Optional[bool] = None
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, outward normals, body ids) in the floor frame at these joints."""
        m, d = self.m, self.d
        d.qpos[:] = m.qpos0
        for n, v in joints.items():
            try:
                d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
            except KeyError:
                pass
        if fingers is None:
            fingers = any("gripper" in k for k in joints)
        mujoco.mj_kinematics(m, d)
        P, N, B = [], [], []
        for b, (p, n) in self.local.items():
            if not fingers and FINGER_BODIES.match(m.body(b).name):
                continue
            R = d.xmat[b].reshape(3, 3)
            P.append(p @ R.T + d.xpos[b])
            N.append(n @ R.T)
            B.append(np.full(len(p), b))
        return np.concatenate(P), np.concatenate(N), np.concatenate(B)


def visible(pts: np.ndarray, nrm: np.ndarray, T: np.ndarray, intr, size, distortion=None, tol: float = 0.006,
            splat: int = 1) -> np.ndarray:
    """Which model points a camera at T (camera -> floor) sees: facing it and in front in a z-buffer."""
    w, h = size
    eye = T[:3, 3]
    facing = np.einsum("ij,ij->i", nrm, eye - pts) > 0
    uv, z = project(pts, T, intr, distortion)
    ok = facing & np.isfinite(uv).all(1) & (z > 0.05)
    ui = np.round(np.nan_to_num(uv[:, 0], nan=-1)).astype(int)
    vi = np.round(np.nan_to_num(uv[:, 1], nan=-1)).astype(int)
    ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    zb = np.full((h, w), np.inf)
    # splat: thin surfaces' samples don't cover every pixel; min over a (2s+1)^2 window
    np.minimum.at(zb, (vi[ok], ui[ok]), z[ok])
    zb = -ndimage.maximum_filter(-np.where(np.isfinite(zb), zb, 1e9), size=2 * splat + 1)
    out = np.zeros(len(pts), bool)
    idx = np.flatnonzero(ok)
    out[idx] = z[idx] <= zb[vi[idx], ui[idx]] + tol
    return out


# --- 1. depth vs model --------------------------------------------------------------------------------
@dataclass
class DepthFit:
    t_mm: np.ndarray  # correction translation, depth optical frame
    r_deg: np.ndarray  # correction rotation (axis-angle), depth optical frame
    scale: float  # depth range scale (1 = none)
    t_std_mm: np.ndarray
    r_std_deg: np.ndarray
    scale_std: float
    n: int
    rms_before_mm: float
    rms_after_mm: float
    bias_before_mm: float  # mean signed distance along the model normal (+ = data outside the model)
    per_body: Dict[str, Dict[str, float]] = field(default_factory=dict)  # mean 3-D offset per body before

    @property
    def T(self) -> np.ndarray:
        return correction(self.t_mm, self.r_deg)


def _table_free(pts: np.ndarray) -> np.ndarray:
    """Points not on a big horizontal surface (the table under the grippers)."""
    from roplay.perception.eyes.scene import find_surfaces

    try:
        surfs, _ = find_surfaces(pts)
    except Exception:  # noqa: BLE001 -- too few points for a plane
        return np.ones(len(pts), bool)
    keep = np.ones(len(pts), bool)
    for s in surfs:
        keep &= np.abs(s.above(pts)) > 0.012
    return keep


def fit_depth(p_cam: np.ndarray, T_d: np.ndarray, model: Tuple[np.ndarray, np.ndarray, np.ndarray],
              dof: str = "6+s", names: Optional[Mapping[int, str]] = None, gates: Sequence[float] = GATES,
              init: Optional[np.ndarray] = None) -> DepthFit:
    """Robust point-to-plane ICP of depth points (camera frame) onto the model surface (floor frame).
    dof: "6" pose, "6+s" pose + range scale, "3" translation only, "3+s"."""
    q, nq, bq = model
    tree = cKDTree(q)
    use_r = dof.startswith("6")
    use_s = dof.endswith("+s")
    R0, t0 = T_d[:3, :3], T_d[:3, 3]
    dR, dt, s = np.eye(3), np.zeros(3), 1.0
    if init is not None:
        dR, dt = init[:3, :3].copy(), init[:3, 3].copy()

    def world(pc):
        return (pc * s) @ dR.T @ R0.T + dt @ R0.T + t0

    def resid(pc, gate):
        pw = world(pc)
        dist, j = tree.query(pw, distance_upper_bound=gate)
        ok = np.isfinite(dist)
        r = np.einsum("ij,ij->i", pw[ok] - q[j[ok]], nq[j[ok]])
        return ok, j[ok], r, pw[ok]

    # before: stats at the uncorrected pose, gate = the widest
    ok0, j0, r0, pw0 = resid(p_cam, gates[0])
    rms_before = float(np.sqrt(np.mean(r0 ** 2))) if len(r0) else np.nan
    bias_before = float(np.median(r0)) if len(r0) else np.nan
    per_body = {}
    if names is not None and len(r0):
        for b in np.unique(bq[j0]):
            sel = bq[j0] == b
            if sel.sum() < 30:
                continue
            per_body[names[int(b)]] = dict(n=int(sel.sum()), along_normal_mm=round(1000 * float(np.median(r0[sel])), 1))

    H = np.eye(7)
    sig2 = 0.0
    n_used = 0
    for gate in gates:
        for _ in range(12):
            ok, j, r, pw = resid(p_cam, gate)
            if len(r) < 50:
                break
            n_c = nq[j] @ R0  # normals in the camera frame
            y = (p_cam[ok] * s) @ dR.T + dt  # corrected camera-frame points
            Jr = np.cross(y, n_c)  # left perturbation y -> y + w x y + dt'
            Jt = n_c
            Js = np.einsum("ij,ij->i", y - dt, n_c)[:, None]  # s -> s (1 + x)
            cols = []
            if use_r:
                cols.append(Jr)
            cols.append(Jt)
            if use_s:
                cols.append(Js)
            J = np.concatenate(cols, 1)
            w = np.clip(1 - (r / TUKEY) ** 2, 0, None) ** 2
            A = (J * w[:, None]).T @ J + 1e-9 * np.eye(J.shape[1])
            g = (J * w[:, None]).T @ r
            x = -np.linalg.solve(A, g)
            k = 0
            if use_r:
                dR = _exp(x[:3]) @ dR
                dt = _exp(x[:3]) @ dt
                k = 3
            dt = dt + x[k:k + 3]
            if use_s:
                s *= 1 + x[k + 3]
            H, n_used = A, int((w > 0).sum())
            sig2 = float(np.sum(w * r ** 2) / max(1, w.sum()))
            if np.linalg.norm(x[:k + 3]) < 1e-6:
                break
    ok, j, r, _ = resid(p_cam, gates[-1])
    rms_after = float(np.sqrt(np.mean(r ** 2))) if len(r) else np.nan
    # covariance (point residuals are correlated: this is a lower bound; use several looks)
    cov = np.linalg.inv(H) * sig2
    std = np.sqrt(np.diag(cov))
    k = 3 if use_r else 0
    r_std = np.rad2deg(std[:3]) if use_r else np.zeros(3)
    t_std = 1000 * std[k:k + 3]
    s_std = float(std[k + 3]) if use_s else 0.0
    return DepthFit(1000 * dt, np.rad2deg(_log(dR)), float(s), t_std, r_std, s_std, n_used,
                    1000 * rms_before, 1000 * rms_after, 1000 * bias_before, per_body)


# --- 2./3. image alignment (chamfer on colour edges) -----------------------------------------------------
def colour_edges(rgb: np.ndarray) -> np.ndarray:
    import cv2

    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    return cv2.Canny(g, 40, 110) > 0


def _chamfer_shift(uv: np.ndarray, dt: np.ndarray, rad: int = 20, clip: float = 6.0,
                   wts: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, float]:
    """Best integer+subpixel shift (du, dv) moving the points onto the edges; (shift, cost, cost at 0)."""
    h, w = dt.shape
    wts = np.ones(len(uv)) if wts is None else wts
    D = np.minimum(dt, clip)
    cost = np.full((2 * rad + 1, 2 * rad + 1), np.inf)
    ui0, vi0 = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    for a, dv in enumerate(range(-rad, rad + 1)):
        for b, du in enumerate(range(-rad, rad + 1)):
            u, v = ui0 + du, vi0 + dv
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if ok.sum() < 0.5 * len(uv):
                continue
            cost[a, b] = float(np.sum(D[v[ok], u[ok]] * wts[ok]) / wts[ok].sum())
    a, b = np.unravel_index(np.argmin(cost), cost.shape)
    sub = np.zeros(2)
    for axis, (i, n) in enumerate(((b, cost.shape[1]), (a, cost.shape[0]))):
        if 0 < i < n - 1:
            c = cost[a, i - 1:i + 2] if axis == 0 else cost[i - 1:i + 2, b]
            den = c[0] - 2 * c[1] + c[2]
            if np.isfinite(den) and den > 1e-9:
                sub[axis] = 0.5 * (c[0] - c[2]) / den
    return np.array([b - rad + sub[0], a - rad + sub[1]]), float(cost[a, b]), float(cost[rad, rad])


def depth_edge_points(depth_m: np.ndarray, jump: float = 0.04) -> np.ndarray:
    """Depth pixels on the near side of a depth jump (occluding contours), as a mask."""
    z = np.where(depth_m > 0, depth_m, np.inf)
    mn = -ndimage.maximum_filter(-z, size=3)  # nearest neighbour depth
    mx = ndimage.maximum_filter(np.where(np.isfinite(z), z, 0), size=3)
    return (depth_m > 0) & (z <= mn + 0.005) & (mx - z > jump)


@dataclass
class RegFit:
    shift_px: np.ndarray  # (du, dv) moving depth content (through the chain) onto the colour edges
    by_range: List[Dict[str, float]]  # the same per range bin: constant -> rotation, ~1/z -> translation
    const_px: np.ndarray  # fitted shift = const + k / z
    k_px_m: np.ndarray
    t_equiv_mm: np.ndarray  # -k / f: the depth<->colour translation error the 1/z part means
    cost: float
    cost0: float
    raw_shift_px: np.ndarray  # depth pixel (u, v) taken as colour pixel (u, v): ~0 = the depth image is registered
    raw_cost: float
    raw_cost0: float


def fit_registration(rgb: np.ndarray, depth_raw: np.ndarray, dcam: DepthCamera, T_c: np.ndarray, cam_c,
                     max_range: float = 2.5) -> RegFit:
    """Depth occluding contours, through the chain into the colour image, against the colour edges
    (any scene with edges at several ranges). Also the raw test: same pixel in both images."""
    dt = ndimage.distance_transform_edt(~colour_edges(rgb))
    dep = depth_raw.astype(float) * dcam.scale
    m = depth_edge_points(dep) & (dep < max_range)
    pc, uv0 = dcam.points_cam(depth_raw, m)
    uv, zc = project(dcam.to_floor(pc), T_c, cam_c.intrinsics, cam_c.distortion)
    ok = np.isfinite(uv).all(1)
    uv, zc, uv0 = uv[ok], zc[ok], uv0[ok]
    shift, c, c0 = _chamfer_shift(uv, dt)
    raw, rc, rc0 = _chamfer_shift(uv0.astype(float), dt)
    rows = []
    for lo, hi in [(0.3, 0.7), (0.7, 1.0), (1.0, 1.4), (1.4, max_range)]:
        sel = (zc >= lo) & (zc < hi)
        if sel.sum() < 200:
            continue
        sh, cc, cc0 = _chamfer_shift(uv[sel], dt)
        rows.append(dict(z_mid=round(float(np.median(zc[sel])), 3), n=int(sel.sum()), du=round(float(sh[0]), 2),
                         dv=round(float(sh[1]), 2), cost=round(cc, 3), cost0=round(cc0, 3)))
    f = np.array(cam_c.intrinsics[:2])
    if len(rows) >= 2:
        A = np.c_[np.ones(len(rows)), [1 / r["z_mid"] for r in rows]]
        W = np.sqrt([r["n"] for r in rows])
        sol = [np.linalg.lstsq(A * W[:, None], np.array([r[k] for r in rows]) * W, rcond=None)[0] for k in ("du", "dv")]
        const, k = np.array([sol[0][0], sol[1][0]]), np.array([sol[0][1], sol[1][1]])
    else:
        const, k = shift.copy(), np.zeros(2)
    return RegFit(shift, rows, const, k, -1000 * k / f, c, c0, raw, rc, rc0)


def fit_colour(rgb: np.ndarray, model_pts: np.ndarray, model_nrm: np.ndarray, T_c: np.ndarray, cam_c
               ) -> Tuple[np.ndarray, float, float, int]:
    """Arm model silhouette (outline of its visible points in the colour image) vs colour edges:
    the pixel shift that puts the model on the image. Returns (shift, cost, cost at 0, n outline px)."""
    w, h = cam_c.size
    vis = visible(model_pts, model_nrm, T_c, cam_c.intrinsics, (w, h), cam_c.distortion)
    uv = project(model_pts[vis], T_c, cam_c.intrinsics, cam_c.distortion)[0]
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    sil = np.zeros((h, w), bool)
    sil[vi, ui] = True
    sil = ndimage.binary_closing(ndimage.binary_dilation(sil, iterations=1), iterations=2)
    outline = sil & ~ndimage.binary_erosion(sil)
    outline[:2] = outline[-2:] = False  # image borders are not edges
    outline[:, :2] = outline[:, -2:] = False
    v, u = np.nonzero(outline)
    dt = ndimage.distance_transform_edt(~colour_edges(rgb))
    sh, c, c0 = _chamfer_shift(np.c_[u, v].astype(float), dt)
    return sh, c, c0, len(u)


# --- one look -----------------------------------------------------------------------------------------
_MODEL: Dict[int, ArmModel] = {}


def arm_model(m: mujoco.MjModel) -> ArmModel:
    if id(m) not in _MODEL:
        _MODEL[id(m)] = ArmModel(m)
    return _MODEL[id(m)]


def _side(name: str) -> str:
    return name[4] if name.startswith("arm_") else name[8]  # arm_l_..., gripper_l_...


@dataclass
class LookData:
    """One look, ready to fit: depth points on the arms (camera frame) and the visible arm model."""

    name: str
    joints: Dict[str, float]
    dcam: DepthCamera
    T_c: np.ndarray
    pc: np.ndarray  # (N, 3) arm depth points, depth camera frame
    model: Tuple[np.ndarray, np.ndarray, np.ndarray]  # visible model points, normals, body ids (floor frame)
    side: np.ndarray  # (M,) 'l' / 'r' per model point
    names: Dict[int, str]


def prepare(frames, calib: Optional[HeadCalib] = None, gate: float = GATES[0]) -> LookData:
    from roplay.perception.eyes.scene import _Robot, flying_pixels

    R = _Robot.get()
    dcam, T_c = head_cameras(R, frames.joints, calib)
    raw = frames.depth_median()
    dep = raw.astype(float) * dcam.scale
    pc, _ = dcam.points_cam(raw, (dep > 0) & (dep < MAX_RANGE) & ~flying_pixels(dep))
    q, nq, bq = arm_model(R.m).surface(frames.joints)
    h, w = raw.shape
    vis = visible(q, nq, dcam.T, dcam.intrinsics, (w, h), dcam.distortion)
    q, nq, bq = q[vis], nq[vis], bq[vis]
    names = {int(b): R.m.body(int(b)).name for b in np.unique(bq)}
    pw = dcam.to_floor(pc)
    near = cKDTree(q).query(pw, distance_upper_bound=gate)[0] < gate
    if near.any():
        near &= _table_free(pw)
    side = np.array([_side(names[int(b)]) for b in bq])
    return LookData(frames.name, dict(frames.joints), dcam, T_c, pc[near], (q, nq, bq), side, names)


def fit_look(L: LookData, dof: str = "6+s", side: Optional[str] = None) -> DepthFit:
    q, nq, bq = L.model
    if side:
        k = L.side == side
        q, nq, bq = q[k], nq[k], bq[k]
        d = cKDTree(q).query(L.dcam.to_floor(L.pc), distance_upper_bound=GATES[0])[0]
        pc = L.pc[d < GATES[0]]
    else:
        pc = L.pc
    return fit_depth(pc, L.dcam.T, (q, nq, bq), dof=dof, names=L.names)


def fit_many(looks: Sequence[LookData], dof: str = "6+s") -> DepthFit:
    """One correction for several looks at once (the camera error is shared; arm poses and head angles
    differ): the points of every look, each against its own model, stacked in camera coordinates.
    Works because the correction is in the camera frame and each look's own pose maps it to the floor."""
    # stack by moving each look's model into its own camera frame: then one 'T' (identity) serves all
    P, Q, N, B = [], [], [], []
    names: Dict[int, str] = {}
    for L in looks:
        Ti = np.linalg.inv(L.dcam.T)
        q, nq, bq = L.model
        P.append(L.pc)
        Q.append(q @ Ti[:3, :3].T + Ti[:3, 3])
        N.append(nq @ Ti[:3, :3].T)
        B.append(bq)
        names.update(L.names)
    # the model clouds of different looks overlap in camera space only if poses repeat: fine for NN
    # (same pose -> same surface); different poses -> different places in the image
    return fit_depth(np.concatenate(P), np.eye(4), (np.concatenate(Q), np.concatenate(N), np.concatenate(B)),
                     dof=dof, names=names)


def _fit_dict(f: DepthFit) -> Dict:
    return dict(t_mm=_r(f.t_mm, 1), r_deg=_r(f.r_deg, 2), scale=round(f.scale, 4), t_std_mm=_r(f.t_std_mm, 1),
                r_std_deg=_r(f.r_std_deg, 2), scale_std=round(f.scale_std, 4), n=f.n,
                rms_before_mm=round(f.rms_before_mm, 2), rms_after_mm=round(f.rms_after_mm, 2),
                bias_before_mm=round(f.bias_before_mm, 2))


def check_look(frames, calib: Optional[HeadCalib] = None, dofs: Sequence[str] = ("3", "6+s"), colour: bool = True) -> Dict:
    """Everything above for one look, read with `calib` (None: the profile's chain)."""
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    cc = R.P.cameras["head_color"]
    L = prepare(frames, calib)
    out: Dict = dict(look=frames.name, head=[round(frames.joints.get(k, 0.0), 3) for k in
                                             ("idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3")],
                     n_data=int(len(L.pc)))
    if len(L.pc) < 300:
        out["error"] = "too few arm points in view"
        return out
    for k in dofs:
        out[f"depth_{k}"] = _fit_dict(fit_look(L, k))
    for s in "lr":
        if (L.side == s).sum() > 200:
            f = fit_look(L, "3", side=s)
            if f.n == 0:  # the arm's model is in view but no depth point lands on it: no fit (not a zero shift)
                continue
            out[f"arm_{s}_3"] = dict(t_mm=_r(f.t_mm, 1), n=f.n, rms_before_mm=round(f.rms_before_mm, 2),
                                    rms_after_mm=round(f.rms_after_mm, 2))
    if colour:
        rf = fit_registration(frames.color, frames.depth_median(), L.dcam, L.T_c, cc)
        out["registration"] = dict(raw_shift_px=_r(rf.raw_shift_px, 2), raw_cost=round(rf.raw_cost, 3),
                                   raw_cost0=round(rf.raw_cost0, 3), shift_px=_r(rf.shift_px, 2),
                                   cost=round(rf.cost, 3), cost0=round(rf.cost0, 3), by_range=rf.by_range,
                                   const_px=_r(rf.const_px, 2), k_px_m=_r(rf.k_px_m, 2),
                                   t_equiv_mm=_r(rf.t_equiv_mm, 1))
        qa, na, _ = arm_model(R.m).surface(frames.joints)
        sh, c, c0, n = fit_colour(frames.color, qa, na, L.T_c, cc)
        out["colour_vs_model"] = dict(shift_px=_r(sh, 2), cost=round(c, 3), cost0=round(c0, 3), n_outline=n)
    return out


def _r(x, n):
    return [round(float(v), n) for v in np.ravel(x)]


def placement_error(X: np.ndarray, joints: Mapping[str, float], truth: HeadCalib,
                    used: Optional[HeadCalib] = None) -> np.ndarray:
    """(N, 3) floor-frame error (m) the eyes make placing points X when reading the head depth image
    with `used` (None: the profile's chain) while `truth` describes the camera: X -> the depth pixel and
    reading `truth` predicts -> unprojected with `used`, minus X."""
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    X = np.atleast_2d(np.asarray(X, float))
    dt_, _ = head_cameras(R, joints, truth)
    du, _ = head_cameras(R, joints, used)
    uv, z = project(X, dt_.T, dt_.intrinsics, dt_.distortion)
    raw = z / dt_.scale  # the depth image's value there
    pc = du.rays(uv[:, 0], uv[:, 1]) * (raw * du.scale)[:, None]
    return du.to_floor(pc) - X
