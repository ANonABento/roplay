"""V2 core: tracks from one video -> a SkillPackage 1.2 draft (pure numpy; no models in here).

Inputs per frame (camera frame, metres): the 21 hand joints (MediaPipe / MANO order: 0 wrist,
4 thumb tip, 8 index tip, 12 middle tip, 16 ring tip, 20 little tip; NaN when not seen) and the
item's points (its mask lifted with depth). Frame 0 also gives the table points. Where they come
from is the caller's business: a dataset's ground truth, or our perception (SAM 3 masks, MediaPipe
hands, RGB-D or monocular depth). The same code makes the draft either way, so the gap between
the two is the perception's error alone.

What it measures, and how (no per-item rules: the same steps for any rigid item):
1. table plane (RANSAC) -> up axis; the item's resting points -> its shape: a cylinder if a circle
   fits the footprint, else a box (min-area rectangle); points well outside the fitted body
   (a handle) make it a "mesh" whose x axis points at them, and it loses its symmetry.
2. the grasp: the first frame where thumb and another fingertip are both on the item (within
   `touch_m` of its points), before it moves. Contacts = those fingertips, moved onto the item's
   surface (the fingertip joint sits ~1 cm out from the pad).
3. the approach: the palm's path over the `approach_s` before the grasp, made perpendicular to the
   line between the contacts (a parallel gripper can only come in that way); its downward tilt.
4. after the grasp the item moves with the hand: its path (centroid) and tilt (the palm frame's
   turn) give the lift `follow` path and the `upright` rule if it stayed upright.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.storage.schemas import SkillPackage

THUMB, TIPS = 4, (8, 12, 16, 20)
PALM = (0, 5, 9, 13, 17)


# --- geometry helpers --------------------------------------------------------------------------

def fit_plane(pts: np.ndarray, iters: int = 300, tol: float = 0.008, seed: int = 0) -> Tuple[np.ndarray, float, float]:
    """RANSAC plane: (unit normal, offset d with n.p + d = 0, inlier fraction)."""
    rng = np.random.default_rng(seed)
    best = (None, 0.0, -1)
    n_pts = len(pts)
    for _ in range(iters):
        a, b, c = pts[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ a
        k = int((np.abs(pts @ n + d) < tol).sum())
        if k > best[2]:
            best = (n, d, k)
    n, d, _ = best
    inl = pts[np.abs(pts @ n + d) < tol]  # refine on the inliers (least squares)
    c = inl.mean(0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]
    d = -n @ c
    return n, float(d), float(len(inl) / n_pts)


def fit_circle(xy: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Algebraic (Kasa) circle fit, then a few Gauss-Newton steps: centre, radius, rms residual."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    c, r = sol[:2], math.sqrt(max(sol[2] + sol[:2] @ sol[:2], 1e-12))
    for _ in range(10):
        dv = xy - c
        dist = np.linalg.norm(dv, axis=1) + 1e-12
        J = np.c_[-dv / dist[:, None], -np.ones(len(xy))]
        res = dist - r
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        c, r = c + step[:2], r + step[2]
    res = np.linalg.norm(xy - c, axis=1) - r
    return c, float(r), float(np.sqrt((res ** 2).mean()))


def min_area_rect(xy: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Centre, angle of its x side, (x, y) sizes of the smallest rectangle around the points."""
    best = None
    for ang in np.radians(np.arange(0.0, 90.0, 1.0)):
        R = np.array([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]])
        q = xy @ R.T
        lo, hi = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, ang, (lo + hi) / 2 @ R, hi - lo)
    _, ang, c, size = best
    return c, float(ang), size


def palm_frame(j: np.ndarray) -> np.ndarray:
    """3x3 rotation of the hand: x wrist -> middle knuckle, z the palm normal."""
    x = j[9] - j[0]
    x /= np.linalg.norm(x)
    s = j[5] - j[17]
    z = np.cross(x, s)
    z /= np.linalg.norm(z)
    return np.c_[x, np.cross(z, x), z]


# --- the draft ---------------------------------------------------------------------------------

@dataclass
class Clip:
    label: str  # what the item is called ("mug", "soup can")
    fps: float
    hand: np.ndarray  # (T, 21, 3) camera frame, NaN where not seen
    obj_pts: List[np.ndarray]  # per frame (N_t, 3) the item's points (masked depth); may be empty
    table_pts: np.ndarray  # (M, 3) frame 0, not the item / hand
    video_uri: str
    depth_mode: str = "rgbd"
    t0_s: float = 0.0
    cam_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # the camera, in the frame of the tracks
    # the item's own surface at rest (N x 3, same frame), when its mesh is known (a model posed by
    # model-based tracking; SAM 3D Objects + FoundationPose in the plan): contacts and pads go onto it
    item_surface: Optional[np.ndarray] = None
    mesh_uri: str = ""


@dataclass
class Draft:
    skill: SkillPackage
    evidence: Dict = field(default_factory=dict)
    to_cam: np.ndarray = field(default_factory=lambda: np.eye(4))  # object frame (at rest) -> camera

    def keypoints_cam(self) -> Dict[str, np.ndarray]:
        R, t = self.to_cam[:3, :3], self.to_cam[:3, 3]
        return {k.name: R @ np.asarray(k.pos_obj_frame) + t for k in self.skill.keypoints}


def _up_frame(n: np.ndarray, d: float, obj0: np.ndarray, cam_hint=np.zeros(3)) -> Tuple[np.ndarray, float]:
    """Plane normal pointing to the side the item is on."""
    if np.median(obj0 @ n + d) < 0:
        n, d = -n, -d
    return n, d


def _surface_snap(p: np.ndarray, shape: Dict, height: float) -> np.ndarray:
    """The nearest point of the fitted body (cylinder / box, sides and top) to an object-frame point."""
    side = _side_snap(p, shape)
    side[2] = float(np.clip(side[2], 0.0, height))
    top = p.copy()
    top[2] = height
    if shape["primitive"] == "cylinder":
        dx, r = shape.get("dx", 0.0), shape["radius"]
        rho = math.hypot(top[0] - dx, top[1])
        if rho > r:
            top[0], top[1] = dx + (top[0] - dx) * r / rho, top[1] * r / rho
    else:
        top[0] = float(np.clip(top[0], -shape["x"] / 2, shape["x"] / 2))
        top[1] = float(np.clip(top[1], -shape["y"] / 2, shape["y"] / 2))
    return side if np.linalg.norm(side - p) <= np.linalg.norm(top - p) else top


def _side_snap(p: np.ndarray, shape: Dict) -> np.ndarray:
    if shape["primitive"] == "cylinder":
        r, dx = shape["radius"], shape.get("dx", 0.0)
        rho = math.hypot(p[0] - dx, p[1])
        if rho < 1e-6:
            return p
        return np.array([dx + (p[0] - dx) * r / rho, p[1] * r / rho, p[2]])
    half = np.array([shape["x"] / 2, shape["y"] / 2])
    q = p[:2].copy()
    i = int(np.argmax(np.abs(q) / half))  # the face it's nearest by fraction
    q[i] = math.copysign(half[i], q[i])
    q[1 - i] = float(np.clip(q[1 - i], -half[1 - i], half[1 - i]))
    return np.array([q[0], q[1], p[2]])


def _snap_to_points(p_cam: np.ndarray, pts: np.ndarray, max_m: float) -> Tuple[np.ndarray, float]:
    """Nearest seen item point to a fingertip (if within max_m)."""
    dist = np.linalg.norm(pts - p_cam, axis=1)
    i = int(np.argmin(dist))
    return (pts[i], float(dist[i])) if dist[i] < max_m else (p_cam, float(dist[i]))


def make_draft(clip: Clip, verb: str = "pick", touch_m: float = 0.025, move_m: float = 0.01,
               approach_s: float = 0.5, part_out_m: float = 0.012, part_frac: float = 0.04,
               lift_cap_m: float = 0.15, antipodal: bool = False,
               max_width_m: float = 0.12, pad_axis: str = "contacts", hold_frames: int = 3) -> Draft:
    T = len(clip.hand)
    ev: Dict = {"frames": T, "fps": clip.fps}
    # 1. table + the item at rest (first frames with item points and no hand on it)
    obj0 = clip.obj_pts[0]
    n, d, inl = fit_plane(clip.table_pts)
    n, d = _up_frame(n, d, obj0)
    ev["table_inliers"] = round(inl, 3)
    h0 = obj0 @ n + d  # heights above the table
    keep = h0 > 0.003
    o = obj0[keep]
    # a frame on the table: z = n, x/y any for now
    ex = np.cross(n, [0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0])
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    P0 = -d * n  # a point on the plane
    xy_all = np.c_[(o - P0) @ ex, (o - P0) @ ey]
    hz = o @ n + d
    height = float(np.percentile(hz, 99))
    # the shape from the sides only: the top face fills the footprint's inside and the bottom rows
    # bleed into the table
    sides = (hz > 0.15 * height) & (hz < 0.85 * height)
    xy = xy_all[sides] if sides.sum() > 30 else xy_all
    c, r, rms = fit_circle(xy)
    for _ in range(2):  # refit on the points near the circle (a handle's points pull it off)
        res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        near = res < max(0.006, 2.5 * float(np.median(res)))
        if near.sum() > 30:
            c, r, rms = fit_circle(xy[near])
    rc, rang, rsize = min_area_rect(xy_all)
    dist_c = np.abs(np.linalg.norm(xy - c, axis=1) - r)
    # body = circle if it explains most points (a handle is a few % of them)
    inside = np.linalg.norm(xy - c, axis=1) < r + part_out_m
    out_frac = 1.0 - inside.mean()
    # round or square: whichever outline the side points sit on more closely
    Rr = np.array([[math.cos(rang), math.sin(rang)], [-math.sin(rang), math.cos(rang)]])
    qr = np.abs((xy - rc) @ Rr.T)
    dist_r = np.minimum(np.abs(qr[:, 0] - rsize[0] / 2), np.abs(qr[:, 1] - rsize[1] / 2))
    use_cyl = bool(np.median(dist_c) < np.median(dist_r) and np.median(dist_c) < 0.006 and r < 0.15)
    ev.update(circle={"c": c.round(4).tolist(), "r": round(r, 4), "rms": round(rms, 4), "out_frac": round(float(out_frac), 3),
                      "median_res": round(float(np.median(dist_c)), 4), "rect_median_res": round(float(np.median(dist_r)), 4)},
              rect={"size": rsize.round(4).tolist(), "angle_deg": round(math.degrees(rang), 1)})
    body_dx = 0.0  # mesh: the round body's centre along x from the object origin (the bounding box's centre)
    if use_cyl:
        cx = c
        if out_frac > part_frac:  # a part sticks out of the round body: x points at it, no symmetry
            v = (xy[~inside] - c).mean(0)
            ax = v / np.linalg.norm(v)
            prim, sym = "mesh", "none"
            reach = float(np.percentile((xy[~inside] - c) @ ax, 98))
            body_dx = -(reach - r) / 2
            cx = c - body_dx * ax
            dims = {"x": round(reach + r, 4), "y": round(2 * r, 4), "z": round(height, 4),
                    "body_radius": round(r, 4), "body_dx": round(body_dx, 4)}
        else:
            ax = np.array([1.0, 0.0])
            prim, sym = "cylinder", "rot_z"
            dims = {"radius": round(r, 4), "height": round(height, 4)}
        shape = {"primitive": "cylinder", "radius": r, "dx": body_dx}
    else:
        cx, ax = rc, np.array([math.cos(rang), math.sin(rang)])
        prim, shape = "box", {"primitive": "box", "x": float(rsize[0]), "y": float(rsize[1])}
        sym = "rot_z_90" if abs(rsize[0] - rsize[1]) < 0.01 else "rot_z_180"
        dims = {"x": round(float(rsize[0]), 4), "y": round(float(rsize[1]), 4), "z": round(height, 4)}
    X = ax[0] * ex + ax[1] * ey
    Y = np.cross(n, X)
    R = np.c_[X, Y, n]  # object -> camera
    origin = P0 + cx[0] * ex + cx[1] * ey
    to_cam = np.eye(4)
    to_cam[:3, :3], to_cam[:3, 3] = R, origin
    to_obj = lambda p: (np.asarray(p) - origin) @ R  # noqa: E731
    S = None
    if clip.item_surface is not None and len(clip.item_surface):
        # the item's mesh: x along its footprint's long axis, pointing at the side that reaches farther
        # from its centre (a handle, a spout) unless the footprint is round; its bounding box sets the
        # origin and the size; any shape
        fxy = np.c_[(clip.item_surface - P0) @ ex, (clip.item_surface - P0) @ ey]
        fc = fxy.mean(0)
        w, V = np.linalg.eigh(np.cov((fxy - fc).T))
        if w[1] > 1.15 * w[0]:
            ax = V[:, 1]
            proj = (fxy - fc) @ ax
            ax = ax if proj.max() >= -proj.min() else -ax
            X = ax[0] * ex + ax[1] * ey
            Y = np.cross(n, X)
            R = np.c_[X, Y, n]
            to_cam[:3, :3] = R
            to_obj = lambda p: (np.asarray(p) - origin) @ R  # noqa: E731
        Sq = to_obj(clip.item_surface)
        cxy = (Sq[:, :2].min(0) + Sq[:, :2].max(0)) / 2
        origin = origin + cxy[0] * X + cxy[1] * Y
        to_cam[:3, 3] = origin
        to_obj = lambda p: (np.asarray(p) - origin) @ R  # noqa: E731
        S = to_obj(clip.item_surface)
        height = float(S[:, 2].max())
        prim, sym, body_dx = "mesh", "none", 0.0
        dims = {"x": round(float(np.ptp(S[:, 0])), 4), "y": round(float(np.ptp(S[:, 1])), 4), "z": round(height, 4)}
        ev["mesh"] = {"points": int(len(S)), "uri": clip.mesh_uri}

    def nearest_s(q):
        i = int(np.argmin(np.einsum("ij,ij->i", S - q, S - q)))
        return S[i].copy(), float(np.linalg.norm(S[i] - q))

    # 2. when the item starts moving, and the grasp frame just before
    def centroid(t):
        p = clip.obj_pts[t]
        return p.mean(0) if len(p) > 20 else np.full(3, np.nan)

    cen = np.array([centroid(t) for t in range(T)])
    hand_ok = ~np.isnan(clip.hand).any(axis=(1, 2))
    rest = np.nanmedian(cen[: max(3, T // 10)], axis=0)
    moved = np.linalg.norm(cen - rest, axis=1)
    if hand_ok.sum() < 5:
        raise ValueError(f"the hand is seen in {int(hand_ok.sum())} of {T} frames: no draft")
    # it has moved when its lowest points leave the table (the hand hiding part of it shifts the
    # centroid but not the bottom); a push along the table: the centroid, 5x the margin
    # (a hand in front of its bottom lifts the lowest seen points, one over its top lowers the
    # highest; a lift raises both)
    hp = np.array([np.percentile(clip.obj_pts[t] @ n + d, [5, 95]) if len(clip.obj_pts[t]) > 20 else [np.nan] * 2
                   for t in range(T)])
    low = hp[:, 0]
    low0 = float(np.nanmedian(low[: max(3, T // 10)]))
    hi0 = float(np.nanmedian(hp[: max(3, T // 10), 1]))
    up = np.nan_to_num(np.minimum(low - low0, hp[:, 1] - hi0), nan=0.0) > move_m
    slid = np.nan_to_num(moved, nan=0.0) > 5 * move_m
    gone = up | slid
    t_move = next((t for t in range(T) if gone[t:t + 3].all() and len(gone[t:t + 3]) == 3), T - 1)
    ev["low_rise_m"] = round(float(np.nanmax(low - low0)), 3) if np.isfinite(low).any() else None

    def to_item(p_cam):
        """Distance to the item at rest: its fitted body (the far side the camera doesn't see too)
        or its seen points (a part sticking out), whichever is nearer."""
        q = to_obj(p_cam)
        if S is not None:
            return nearest_s(q)[1]
        seen = float(np.min(np.linalg.norm(obj0 - p_cam, axis=1)))
        if shape["primitive"] == "cylinder":
            qq = np.array([math.hypot(q[0] - body_dx, q[1]) - r, abs(q[2] - height / 2) - height / 2])
        else:
            qq = np.abs(q - np.array([0.0, 0.0, height / 2])) - np.array([shape["x"] / 2, shape["y"] / 2, height / 2])
        body = abs(float(min(qq.max(), 0.0) + np.linalg.norm(np.maximum(qq, 0.0))))
        return min(seen, body)

    def touching(t):
        if not hand_ok[t] or t > t_move:
            return np.inf, []
        dd = {k: to_item(clip.hand[t, k]) for k in (THUMB, *TIPS)}
        fingers = [k for k in TIPS if dd[k] < touch_m]
        return dd[THUMB], fingers

    t_grasp = None
    for t in range(t_move + 1):
        dth, fingers = touching(t)
        if dth < touch_m and fingers:
            t_grasp = t
            break
    if t_grasp is None:  # never saw both on it: the last hand frame before it moved
        t_grasp = max([t for t in range(t_move + 1) if hand_ok[t]] or [0])
        ev["grasp_fallback"] = True
    # use the hand a few frames on (fingers closed) but not past the start of the motion
    t_c = min(t_move, t_grasp + int(round(0.2 * clip.fps)))
    while t_c > 0 and not hand_ok[t_c]:
        t_c -= 1
    # the hand at the grasp: per joint, the median over the frames around it while the item is still at
    # rest (a tracker's jitter averages out; the fingers barely move then)
    win = [t for t in range(max(0, t_c - hold_frames), min(t_move, t_c + hold_frames) + 1) if hand_ok[t]] or [t_c]
    J = np.median(clip.hand[win], axis=0)
    ev["hand_frames_at_grasp"] = len(win)
    _, fingers = touching(t_c)
    if not fingers:  # opposing finger = the tip farthest from the thumb among index / middle
        fingers = [max((8, 12), key=lambda k: np.linalg.norm(J[k] - J[THUMB]))]
    ev.update(t_move=int(t_move), t_grasp=int(t_grasp), t_contact=int(t_c), fingers=fingers)

    # contacts: each fingertip onto the item at rest: the fitted body's surface, or the nearest seen
    # point of a part sticking out (a handle) when that is nearer
    q0 = np.array([to_obj(p) for p in obj0])
    on_body = lambda p: S is not None or prim != "mesh" or math.hypot(p[0] - body_dx, p[1]) <= r + part_out_m  # noqa: E731
    part_pts = q0[[not on_body(q) for q in q0]] if prim == "mesh" and S is None else np.zeros((0, 3))

    def onto_item(p_cam):
        q = to_obj(p_cam)
        if S is not None:
            return nearest_s(q)
        b = _surface_snap(q, shape, height)
        if len(part_pts):
            i = int(np.argmin(np.linalg.norm(part_pts - q, axis=1)))
            if np.linalg.norm(part_pts[i] - q) < np.linalg.norm(b - q):
                return part_pts[i].copy(), float(np.linalg.norm(part_pts[i] - q))
        return b, float(np.linalg.norm(b - q))

    kth, d_th = onto_item(J[THUMB])
    kfi, d_fi = onto_item(J[list(fingers)].mean(0))
    ev["tip_to_item_m"] = {"thumb": round(d_th, 4), "finger": round(d_fi, 4)}
    # a fingertip on the far side of the item is a hand tracker's guess (it can't see it): when one
    # contact faces the camera and the other doesn't, the hidden one goes opposite the seen one
    # (a pinch's pads face each other through the item), at the same height
    if antipodal and prim in ("cylinder", "box", "mesh") and on_body(kth) and on_body(kfi):
        cam = to_obj(np.asarray(clip.cam_pos, float))

        def faces_cam(k):
            nrm = np.r_[k[:2] - [body_dx, 0.0], 0.0] if shape["primitive"] == "cylinder" else \
                np.r_[np.sign(k[:2]) * (np.abs(k[:2]) / np.array([shape["x"], shape["y"]]) * 2 >= 0.999), 0.0]
            return float(nrm @ (cam - k)) > 0

        seen = (faces_cam(kth), faces_cam(kfi))
        ev["contact_faces_camera"] = {"thumb": seen[0], "finger": seen[1]}
        if seen[0] != seen[1]:
            a, b = (kth, kfi) if seen[0] else (kfi, kth)  # a: seen, b: hidden
            opp = np.r_[2 * np.array([body_dx, 0.0]) - a[:2], b[2]] if shape["primitive"] == "cylinder" else \
                np.r_[-a[0] if abs(abs(a[0]) - shape["x"] / 2) < 1e-6 else a[0],
                      -a[1] if abs(abs(a[1]) - shape["y"] / 2) < 1e-6 else a[1], b[2]]
            opp = _surface_snap(opp, shape, height)
            ev["hidden_contact_moved_m"] = round(float(np.linalg.norm(opp - b)), 4)
            if seen[0]:
                kfi = opp
            else:
                kth = opp

    def where(p):
        part = "the part sticking out (handle)" if prim == "mesh" and not on_body(p) else "body"
        lvl = "top" if p[2] > 0.8 * height else ("upper" if p[2] > 0.5 * height else "lower")
        return f"{part}, {lvl} ({p[2] * 100:.1f} cm up)"

    # 3. approach: palm path before contact, perpendicular to the contact line
    w = int(round(approach_s * clip.fps))
    ts = [t for t in range(max(0, t_c - w), t_c + 1) if hand_ok[t]]
    palm = np.array([to_obj(clip.hand[t][list(PALM)].mean(0)) for t in ts])
    # the gripper's pads: a parallel gripper needs them facing each other through the item, so the
    # hand's two contacts (a chord, often not opposite) become the opposite pair along their line,
    # at their mean height. On a part sticking out (a handle) the hand's contacts are kept.
    pa, pb = kth.copy(), kfi.copy()
    if on_body(kth) and on_body(kfi):
        u = np.r_[(kfi - kth)[:2], 0.0]
        if pad_axis == "mcp":  # HumanEgo: the jaw's closing axis from the knuckles (the palm's normal),
            #                    which holds steady when the fingertips close on the item
            pn = np.cross(J[5] - J[0], J[17] - J[0]) @ R  # object axes
            pn = np.r_[pn[:2], 0.0]
            if np.linalg.norm(pn) > 1e-6:
                u = pn * (1.0 if pn @ u >= 0 else -1.0)
        u /= np.linalg.norm(u) + 1e-12
        zc = float(np.clip((kth[2] + kfi[2]) / 2, 0.0, height))
        if S is not None:  # the item's own surface: along the pad line, the widest span within 3 cm of the
            #                person's contacts (the line through the middle of a round body, not a chord),
            #                its two ends = the pads
            v = np.cross([0.0, 0.0, 1.0], u)
            best = None
            for o in np.linspace(-0.03, 0.03, 13):
                m = (kth + kfi) / 2 + o * v
                rel = S - m
                s_along = rel @ u
                near = np.linalg.norm(rel - np.outer(s_along, u), axis=1) < 0.006
                if near.sum() >= 2:
                    span = float(s_along[near].max() - s_along[near].min())
                    if best is None or span > best[0] + 1e-4 or (abs(span - best[0]) <= 1e-4 and abs(o) < abs(best[1])):
                        best = (span, o, S[near][np.argmin(s_along[near])].copy(), S[near][np.argmax(s_along[near])].copy())
            if best is not None:
                pa, pb = best[2], best[3]
                ev["pad_line_offset_m"] = round(float(best[1]), 3)
        elif shape["primitive"] == "cylinder":
            c0 = np.array([body_dx, 0.0, zc])
            pa, pb = c0 - shape["radius"] * u, c0 + shape["radius"] * u
        else:
            i = int(np.argmax(np.abs(u[:2])))
            half = (shape["x"] / 2, shape["y"] / 2)[i]
            m = (kth + kfi) / 2
            pa, pb = m.copy(), m.copy()
            pa[i], pb[i] = -math.copysign(half, u[i]), math.copysign(half, u[i])
            pa[2] = pb[2] = zc
            j = 1 - i
            hj = (shape["x"] / 2, shape["y"] / 2)[j]
            pa[j] = pb[j] = float(np.clip(m[j], -hj, hj))
    if np.linalg.norm(pb - pa) > max_width_m:  # the opposite pair is wider than the gripper: keep the hand's
        pa, pb = kth.copy(), kfi.copy()
        ev["pads_kept_hand_contacts"] = True
    ev["pads_from_hand_m"] = [round(float(np.linalg.norm(pa - kth)), 4), round(float(np.linalg.norm(pb - kfi)), 4)]
    grip_c = (pa + pb) / 2
    a = grip_c - palm[0] if len(palm) > 1 else -np.array([1.0, 0, 0])
    line = pb - pa
    line /= np.linalg.norm(line) + 1e-12
    a = a - (a @ line) * line
    a /= np.linalg.norm(a)
    tilt = math.degrees(math.asin(float(np.clip(-a[2], -1.0, 1.0))))
    path_len = float(np.linalg.norm(np.diff(palm, axis=0), axis=1).sum()) if len(palm) > 1 else 0.0
    ev.update(approach_obj=a.round(3).tolist(), approach_tilt_deg=round(tilt, 1), palm_path_m=round(path_len, 3),
              wrist_path_obj=[to_obj(clip.hand[t][0]).round(4).tolist() for t in ts])
    # from the side up to 60 deg down (the planner's tilt range), from above when steeper
    side = tilt < 60.0 and math.hypot(a[0], a[1]) > 1e-3
    if side:
        h = np.array([a[0], a[1]]) / math.hypot(a[0], a[1])
        t_use = float(np.clip(tilt, 0.0, 60.0))
        lo, hi = max(0.0, t_use - 15.0), min(60.0, t_use + 15.0)
        approach = (round(float(h[0]), 3), round(float(h[1]), 3), 0.0)  # the heading; the tilt goes in tilt_deg
    else:
        lo = hi = 0.0
        approach = (0.0, 0.0, -1.0)

    # 4. after the grasp: the item's path (centroid) and turn (the hand's palm frame)
    after = [t for t in range(t_c, T) if hand_ok[t] and not np.isnan(cen[t]).any()]
    Rp0 = palm_frame(clip.hand[t_c])
    path, tilts = [], []
    for t in after:
        dp = (cen[t] - rest) @ R  # object axes at rest (x / y turn with the object's yaw, z up)
        Rt = palm_frame(clip.hand[t]) @ Rp0.T
        z_now = Rt @ n
        tilts.append(math.degrees(math.acos(float(np.clip(z_now @ n, -1.0, 1.0)))))
        path.append(((t - t_c) / clip.fps, dp))
    ztop = max((p[2] for _, p in path), default=0.0)
    t_top = next((tt for tt, p in path if p[2] >= min(ztop, lift_cap_m) - 0.005), path[-1][0] if path else 1.0)
    lift_wps = [(tt, p) for tt, p in path if tt <= t_top]
    step = max(1, len(lift_wps) // 6)
    lift_wps = lift_wps[::step] + ([lift_wps[-1]] if lift_wps and (len(lift_wps) - 1) % step else [])
    lift_wps = [(tt, np.r_[p[:2], min(p[2], lift_cap_m)]) for tt, p in lift_wps]
    if lift_wps:
        lift_wps[0] = (0.0, np.zeros(3))
    max_tilt = max(tilts[: len(lift_wps) * step + 1], default=0.0)
    ev.update(lift_m=round(float(min(ztop, lift_cap_m)), 3), lift_s=round(float(t_top), 2),
              max_tilt_deg=round(float(max_tilt), 1))
    wp = lambda tt, p: {"t": round(float(tt), 3), "pos": [round(float(v), 4) for v in p], "quat": [0.0, 0.0, 0.0, 1.0]}  # noqa: E731
    lift_c = [{"kind": "follow", "keypoints": ["pad_a", "pad_b"], "path": [wp(tt, p) for tt, p in lift_wps]}]
    if max_tilt < 25.0:
        lift_c.append({"kind": "upright", "tol_deg": round(float(max(15.0, max_tilt + 10.0)), 1)})
    traj = [wp(tt, p) for tt, p in path[:: max(1, len(path) // 12)]]

    # QA: how much of the clip the hand was seen, contact distances, plane fit
    qa = float(np.nan_to_num(np.clip(hand_ok.mean() * inl * (1.0 if not ev.get("grasp_fallback") else 0.5)
                       * math.exp(-max(d_th, d_fi) / 0.03), 0.0, 1.0)))
    head = clip.label.split()[-1]
    kps = [{"name": "contact_thumb", "pos_obj_frame": kth.round(4).tolist(), "desc": "thumb pad: " + where(kth)},
           {"name": "contact_finger", "pos_obj_frame": kfi.round(4).tolist(),
            "desc": f"{'+'.join({8: 'index', 12: 'middle', 16: 'ring', 20: 'little'}[f] for f in fingers)} pad: " + where(kfi)},
           {"name": "pad_a", "pos_obj_frame": pa.round(4).tolist(), "desc": "gripper pad on the thumb's side: " + where(pa)},
           {"name": "pad_b", "pos_obj_frame": pb.round(4).tolist(), "desc": "gripper pad on the fingers' side: " + where(pb)},
           {"name": "top_center", "pos_obj_frame": [round(body_dx, 4), 0.0, round(height, 4)], "desc": "top of the body, centre"},
           {"name": "bottom_center", "pos_obj_frame": [round(body_dx, 4), 0.0, 0.0], "desc": "where it stands, centre"}]
    d = {
        "skill_id": f"{verb}_{clip.label.replace(' ', '_')}_video",
        "skill_type": "manipulation",
        "source_metadata": {"video_uri": clip.video_uri, "depth_mode": clip.depth_mode,
                            "clip_window_sec": [round(clip.t0_s, 3), round(clip.t0_s + T / clip.fps, 3)],
                            "qa_confidence_score": round(qa, 3)},
        "object_abstraction": {"semantic_tags": list(dict.fromkeys([clip.label, head])), "primitive_type": prim,
                               **({"mesh_uri": clip.mesh_uri} if clip.mesh_uri else {}),
                               "dimensions_m": dims,
                               "physical_priors": {"estimated_mass_kg": 0.2, "prior_source": "vid2sim:default_guess"},
                               "symmetry": sym},
        "object_trajectory_6dof": traj,
        "verified_embodiments": {},
        "keypoints": kps,
        # the hand's side, and the other side of the same pad line (a parallel gripper can close
        # on it from either; the planner's checks say which one is clear)
        "grasps": [{"name": "video", "kind": "pinch", "contacts": ["pad_a", "pad_b"],
                    "approach_obj_frame": approach, "tilt_deg": (round(lo, 1), round(hi, 1)), "pre_m": 0.09}]
        + ([{"name": "video_other_side", "kind": "pinch", "contacts": ["pad_a", "pad_b"],
             "approach_obj_frame": (-approach[0], -approach[1], 0.0), "tilt_deg": (round(lo, 1), round(hi, 1)),
             "pre_m": 0.09}] if side and sym != "rot_z" else []),  # a round item turns any grasp to face the robot already
        "stages": [{"name": "approach"},
                   {"name": "close", "expect": {"holding": True, "gap_vs_contacts_m": (-0.02, 0.01)}},
                   {"name": "lift", "constraints": lift_c, "expect": {"holding": True}}],
    }
    return Draft(SkillPackage.model_validate(d), ev, to_cam)


def keypoint_errors(draft: Draft, gt: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Camera-frame distance (m) between the draft's keypoints and ground-truth points of the same name."""
    kc = draft.keypoints_cam()
    return {k: float(np.linalg.norm(kc[k] - np.asarray(v))) for k, v in gt.items() if k in kc}


def contact_width(skill: SkillPackage, names: Sequence[str] = ("contact_thumb", "contact_finger")) -> float:
    a, b = (np.asarray(skill.keypoint(n).pos_obj_frame) for n in names)
    return float(np.linalg.norm(a - b))


def first(seq, default=None) -> Optional[int]:
    return next(iter(seq), default)


def pad_axis_err(draft: Draft, gt_a, gt_b) -> float:
    """Angle (deg, 0-90) between the draft's pad line and a reference contact line, both laid flat on
    the table (the pinch line has no sign)."""
    kc = draft.keypoints_cam()
    up = draft.to_cam[:3, 2]
    flat = lambda v: v - (v @ up) * up  # noqa: E731
    a, b = flat(kc["pad_b"] - kc["pad_a"]), flat(np.asarray(gt_b) - np.asarray(gt_a))
    c = abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return round(math.degrees(math.acos(min(1.0, c))), 1)
