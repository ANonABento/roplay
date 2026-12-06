"""3-D from one fixed camera that sees the table (run 3, sim v2): the camera from the table's white edge lines,
and 2-D whole-body keypoints lifted to 3-D joints in the table frame.

* **Camera** -- the table top's four white edge lines (found near a rough quad, e.g. from a segmentation mask)
  give four corners; with the principal point at the image centre and square pixels the plane homography gives
  the focal length (two constraints, least squares) and the pose (solvePnP). The table is ITTF size
  (2.74 x 1.525 m); the edge lines are 2 cm wide, their centres 1 cm in from the edges.
* **Lifting** (`lift_clip`) -- per clip, a sparse least-squares fit of every joint's 3-D position: the 2-D
  reprojection (weighted by the keypoint score), constant bone lengths (one per bone per clip, left = right,
  a weak anthropometric prior), smooth motion (second differences; looser for wrists / hands, which are fast
  and blurred), feet near the floor. Initialised on each joint's ray at the depth of the feet (back-projected
  onto the floor). One camera cannot see depth directly: the bone lengths and smoothness carry it; the
  quality is measured on synthetic strokes through the same camera (scripts/pose/lift_check.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally.human import BONES, FLOOR_Z, J, JOINTS, WHOLEBODY_IDX

TABLE_HX, TABLE_HY = 1.37, 0.7625
LINE_IN = 0.0  # refine_edges finds the table top's outer boundary (the edge line's outer side)


@dataclass
class Camera:
    K: np.ndarray  # 3x3
    R: np.ndarray  # world (table frame) -> camera
    t: np.ndarray
    size: Tuple[int, int]  # (w, h)

    def project(self, X: np.ndarray) -> np.ndarray:
        """(..., 3) world -> (..., 2) pixels."""
        Xc = X @ self.R.T + self.t
        uv = Xc @ self.K.T
        return uv[..., :2] / uv[..., 2:3]

    def depth(self, X: np.ndarray) -> np.ndarray:
        return (X @ self.R.T + self.t)[..., 2]

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t

    def ray(self, uv: np.ndarray) -> np.ndarray:
        """Unit directions (world) through pixels uv (..., 2)."""
        x = np.concatenate([uv, np.ones(uv.shape[:-1] + (1,))], -1) @ np.linalg.inv(self.K).T
        d = x @ self.R  # camera -> world: R^T x
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def on_plane_z(self, uv: np.ndarray, z: float) -> np.ndarray:
        """Back-project pixels onto the plane z (world)."""
        d = self.ray(uv)
        c = self.centre
        s = (z - c[2]) / d[..., 2]
        return c + d * s[..., None]

    def to_json(self) -> Dict:
        return {"K": self.K.tolist(), "R": self.R.tolist(), "t": self.t.tolist(), "size": list(self.size)}

    @staticmethod
    def from_json(d: Dict) -> "Camera":
        return Camera(np.array(d["K"]), np.array(d["R"]), np.array(d["t"]), tuple(d["size"]))


# --- table edges -> camera ----------------------------------------------------------------------
def _order_quad(q: np.ndarray) -> np.ndarray:
    """Corners ordered: far-left, far-right, near-right, near-left (image: far = smaller v)."""
    q = np.asarray(q, float)
    by_v = q[np.argsort(q[:, 1])]
    far, near = by_v[:2], by_v[2:]
    far = far[np.argsort(far[:, 0])]
    near = near[np.argsort(near[:, 0])]
    return np.array([far[0], far[1], near[1], near[0]])


def refine_edges(img_bgr: np.ndarray, quad: np.ndarray, search: int = 14) -> Tuple[np.ndarray, Dict]:
    """The four white edge lines near a rough quad (far-left, far-right, near-right, near-left): along each
    edge, the whitest pixel (bright, unsaturated) within +-search px across it; a robust line fit; corners
    are the lines' intersections. Returns (corners, diagnostics)."""
    import cv2

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    Hh, Ss, Vv = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    # the table top: saturated blue, or its white edge line (whitish, brighter than the blue)
    top = ((Ss > 150) & (Hh >= 100) & (Hh <= 135) & (Vv > 50)) | ((Vv > 140) & (Ss < 140))
    top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    h, w = top.shape
    cen = quad.mean(0)
    lines, diag = [], {}
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        u = d / L
        n = np.array([-u[1], u[0]])
        if np.dot(cen - (a + b) / 2, n) > 0:  # n points outward
            n = -n
        pts = []
        for s in np.linspace(0.04, 0.96, 120):
            p = a + d * s
            offs = np.arange(-2 * search, search + 1)  # from inside the quad outward
            q = p[None] + offs[:, None] * n[None]
            qi = np.round(q).astype(int)
            ok = (qi[:, 0] >= 0) & (qi[:, 0] < w) & (qi[:, 1] >= 0) & (qi[:, 1] < h)
            if not ok.all():
                continue
            v = top[qi[:, 1], qi[:, 0]]
            if not v[: search // 2].all():  # the inside must be table top here (not a player / the net)
                continue
            j = int(np.argmin(v)) if not v.all() else None  # first non-top pixel walking outward
            if j is None or j == 0:
                continue
            pts.append((q[j - 1] + q[j]) / 2)
        pts = np.array(pts, np.float32)
        if len(pts) < 10:
            raise RuntimeError(f"edge {k}: only {len(pts)} white points")
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        res = np.abs((pts[:, 0] - x0) * vy - (pts[:, 1] - y0) * vx)
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
        diag[f"edge{k}"] = {"points": int(len(pts)), "resid_px_med": float(np.median(res))}
    corners = []
    for k in range(4):
        (p1, d1), (p2, d2) = lines[(k - 1) % 4], lines[k]
        A = np.array([d1, -d2]).T
        s = np.linalg.solve(A, p2 - p1)
        corners.append(p1 + d1 * s[0])
    return np.array(corners), diag


def world_corners(left_is_neg_x: bool = True) -> np.ndarray:
    """World points of the edge-line corners in the order far-left, far-right, near-right, near-left: x to the
    image's right, y away from the camera (far edge +y), z up."""
    hx, hy = TABLE_HX - LINE_IN, TABLE_HY - LINE_IN
    return np.array([[-hx, hy, 0], [hx, hy, 0], [hx, -hy, 0], [-hx, -hy, 0]], float)


def camera_from_corners(corners: np.ndarray, size: Tuple[int, int], f: Optional[float] = None) -> Tuple[Camera, Dict]:
    """Camera (K, R, t) from the four table corners (image, ordered as world_corners)."""
    import cv2

    w, h = size
    cx, cy = (w - 1) / 2, (h - 1) / 2
    Wp = world_corners()
    H, _ = cv2.findHomography(Wp[:, :2], corners)
    Hc = H.copy()
    Hc[0] -= cx * H[2]
    Hc[1] -= cy * H[2]
    h1, h2 = Hc[:, 0], Hc[:, 1]
    est = []
    den = h1[2] * h2[2]
    if abs(den) > 1e-12:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
        if f2 > 0:
            est.append(np.sqrt(f2))
    den = h2[2] ** 2 - h1[2] ** 2
    if abs(den) > 1e-12:
        f2 = (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / den
        if f2 > 0:
            est.append(np.sqrt(f2))
    def solve(fv):
        K = np.array([[fv, 0, cx], [0, fv, cy], [0, 0, 1.0]])
        ok, rv, tv = cv2.solvePnP(Wp, corners.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        R, _ = cv2.Rodrigues(rv)
        cam = Camera(K, R, tv.ravel(), (w, h))
        return cam, np.linalg.norm(cam.project(Wp) - corners, axis=1)

    if f is None:  # the homography's closed forms are ill-conditioned at a grazing view: search f instead
        grid = np.arange(900.0, 2400.0, 5.0)
        errs = [float(solve(fv)[1].mean()) for fv in grid]
        f_use = float(grid[int(np.argmin(errs))])
    else:
        f_use = float(f)
    cam, err = solve(f_use)
    return cam, {"f_closed_form": [float(x) for x in est], "f": f_use, "corner_err_px": err.round(2).tolist(),
                 "camera_centre": cam.centre.round(3).tolist()}


# --- lifting -------------------------------------------------------------------------------------
# bone length priors (fraction of body height; Winter / Drillis-Contini), for the weak prior only
BONE_FRAC = {("l_sho", "r_sho"): 0.20, ("l_hip", "r_hip"): 0.11, ("l_sho", "l_elb"): 0.186, ("l_elb", "l_wri"): 0.146,
             ("l_hip", "l_knee"): 0.245, ("l_knee", "l_ank"): 0.246, ("l_sho", "l_hip"): 0.29, ("l_wri", "l_middle"): 0.05}
FAST = {J[n] for n in ("l_wri", "r_wri", "l_index", "l_middle", "l_pinky", "r_index", "r_middle", "r_pinky", "l_elb", "r_elb")}
ANKLE_Z = FLOOR_Z + 0.07


def _bone_key(a: str, b: str) -> Tuple[str, str]:
    """The left-side key for a bone (left = right share one length)."""
    sw = lambda s: s.replace("r_", "l_", 1) if s.startswith("r_") else s  # noqa: E731
    return (sw(a), sw(b))


def wholebody_to_joints(kp133: np.ndarray) -> np.ndarray:
    """(T, 133, 3) COCO-WholeBody keypoints -> (T, J, 3) for this skeleton (x, y, score)."""
    return kp133[:, WHOLEBODY_IDX, :]


def lift_clip(kp: np.ndarray, cam: Camera, fps: float, height_prior: float = 1.75, min_score: float = 1.5, full_score: float = 3.5,
              px_sigma: float = 4.0, acc_sigma: float = 0.006, acc_sigma_fast: float = 0.03,
              init_root: Optional[np.ndarray] = None, iters: int = 60) -> Tuple[np.ndarray, Dict]:
    """kp (T, J, 3): x, y, score per joint per frame. Returns joints (T, J, 3) in the camera's world frame and
    diagnostics (reprojection px, bone lengths and their spread). acc_sigma*: m per frame^2 at `fps` (scaled
    from 120 fps)."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    T, nJ = kp.shape[:2]
    sc = (120.0 / fps) ** 2
    acc_s = np.where(np.isin(np.arange(nJ), list(FAST)), acc_sigma_fast, acc_sigma) * sc
    w = np.clip((kp[..., 2] - min_score) / (full_score - min_score), 0, 1)  # RTMW's SimCC peaks: ~0-7
    uv = kp[..., :2]
    # root depth from the feet on the floor: per frame the lower ankle back-projected onto the ankle plane
    ank = [J["l_ank"], J["r_ank"]]
    feet = []
    for t in range(T):
        pts = [cam.on_plane_z(uv[t, a], ANKLE_Z) for a in ank if w[t, a] > 0]
        feet.append(np.mean(pts, 0) if pts else np.full(3, np.nan))
    feet = np.array(feet)
    if init_root is not None:
        feet[:] = init_root
    good = np.all(np.isfinite(feet), 1)
    if not good.any():
        raise RuntimeError("no feet seen")
    med = np.median(feet[good], 0)
    feet[~good] = med
    # smooth the root (it moves slowly)
    from scipy.ndimage import uniform_filter1d

    feet = uniform_filter1d(feet, size=max(3, int(fps * 0.1)), axis=0, mode="nearest")
    X0 = np.zeros((T, nJ, 3))
    for t in range(T):
        dep = cam.depth(feet[t] + np.array([0, 0, 0.9]))
        rays = cam.ray(uv[t])
        c = cam.centre
        # point on the ray whose camera depth = the root's
        zc = (rays @ cam.R.T)[:, 2]
        X0[t] = c + rays * (dep / np.maximum(zc, 1e-6))[:, None]
    bones = [(J[a], J[b]) for a, b in BONES]
    keys = sorted({_bone_key(a, b) for a, b in BONES})
    kidx = {k: i for i, k in enumerate(keys)}
    bmap = [kidx[_bone_key(a, b)] for a, b in BONES]
    L0 = np.array([BONE_FRAC.get(k, 0.1) * height_prior for k in keys])
    nX = T * nJ * 3
    x0 = np.concatenate([X0.ravel(), L0])

    def resid(x):
        X = x[:nX].reshape(T, nJ, 3)
        L = x[nX:]
        r_proj = ((cam.project(X) - uv) / px_sigma * w[..., None]).ravel()
        d = X[:, [a for a, _ in bones]] - X[:, [b for _, b in bones]]
        r_bone = ((np.linalg.norm(d, axis=-1) - L[bmap][None]) / 0.01).ravel()
        acc = (X[2:] - 2 * X[1:-1] + X[:-2]) / acc_s[None, :, None]
        r_acc = acc.ravel()
        r_floor = np.minimum(X[:, ank, 2] - ANKLE_Z, 0) / 0.02  # never below the floor
        r_floor2 = (X[:, ank, 2].min(1) - ANKLE_Z) / 0.05  # one foot on the floor
        r_prior = (L - L0) / (0.15 * L0)
        return np.concatenate([r_proj, r_bone, r_acc, r_floor.ravel(), r_floor2, r_prior])

    # sparsity
    n_proj = T * nJ * 2
    n_bone = T * len(bones)
    n_acc = (T - 2) * nJ * 3
    n_f1, n_f2 = T * 2, T
    m = n_proj + n_bone + n_acc + n_f1 + n_f2 + len(keys)
    S = lil_matrix((m, nX + len(keys)), dtype=np.int8)
    vi = lambda t, j: (t * nJ + j) * 3  # noqa: E731
    r = 0
    for t in range(T):
        for j in range(nJ):
            for k in range(2):
                S[r, vi(t, j):vi(t, j) + 3] = 1
                r += 1
    for t in range(T):
        for bi, (a, b) in enumerate(bones):
            S[r, vi(t, a):vi(t, a) + 3] = 1
            S[r, vi(t, b):vi(t, b) + 3] = 1
            S[r, nX + bmap[bi]] = 1
            r += 1
    for t in range(T - 2):
        for j in range(nJ):
            for k in range(3):
                for dt in range(3):
                    S[r, vi(t + dt, j) + k] = 1
                r += 1
    for t in range(T):
        for a in ank:
            S[r, vi(t, a) + 2] = 1
            r += 1
    for t in range(T):
        for a in ank:
            S[r, vi(t, a) + 2] = 1
        r += 1
    for i in range(len(keys)):
        S[r, nX + i] = 1
        r += 1
    assert r == m
    sol = least_squares(resid, x0, jac_sparsity=S.tocsr(), method="trf", x_scale="jac", max_nfev=iters, loss="soft_l1", f_scale=2.0)
    X = sol.x[:nX].reshape(T, nJ, 3)
    L = sol.x[nX:]
    err = np.linalg.norm(cam.project(X) - uv, axis=-1)
    d = np.linalg.norm(X[:, [a for a, _ in bones]] - X[:, [b for _, b in bones]], axis=-1)
    diag = {"reproj_px_med": float(np.median(err[w > 0])) if (w > 0).any() else None,
            "reproj_px_p90": float(np.percentile(err[w > 0], 90)) if (w > 0).any() else None,
            "bone_len": {f"{k[0]}-{k[1]}": round(float(v), 3) for k, v in zip(keys, L)},
            "bone_sd_mm": float(np.median(d.std(0)) * 1e3), "cost": float(sol.cost), "nfev": int(sol.nfev)}
    return X, diag
