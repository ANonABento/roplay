"""The parallel gripper's fingers as geometry, and how an item fits between them.

The OmniPicker's fingers are not parallel plates: the linkage turns them as they open, so open wide
they form a V (twin, 95 mm reading: tip gap 103 mm, 20 mm in from the tips ~87 mm, 30 mm in ~80 mm).
An opening chosen as "item + a little" therefore lands the finger's root on the item's top edge
(real pick 2026-12-04 12:59: hand 8 mm high, fingers settled 92.7 mm on a 75 mm cube). So the
opening and how deep the item goes between the fingers are chosen together, from the finger faces
measured on the robot model's own collision meshes:

- `FingerProfile`: for every opening (width reading) and every depth along the approach (TCP z),
  how far each finger's face is from the TCP's centre plane, and where the fingertip is. Only the
  distal `pad_len_m` of each finger (the pads) may touch an item open (the ghost check); the rest of
  the finger keeps the touch gap like any other gripper part.
- `fit_grip`: the smallest opening whose faces clear the item by the side margin at every depth the
  item reaches into the hand, the item backed out of the hand (grasp point moved back along the
  approach) as little as needed so that, closing, the fingers don't meet it first on the edge of its
  end nearest the palm (a box's top edge from above) -- there only the pads may touch it; a smooth
  face further in (a can's side) may meet any part of the finger: open wide, the V's tips are steep
  (20-27 deg at 95 mm) and a round item pinched by the pads alone squirts out (twin soda cup
  2026-12-03) -- and the reading the fingers should stall at (the gate after closing compares with
  it: a stall much wider = an edge).
- the finger's other links (`link_bodies`: the OmniPicker's middle link2 and the linkage, from the same model): open
  they keep the ghost's touch gap from the item, and at the stall they stay behind the pads by the pads' squeeze sink
  (`_links_why`) -- the twin's gate lets only the fingertip bodies press into the item (12-15 bottle: link2 0.6-0.9 mm
  into a box's near vertical edges refused grips the pads-only fit had passed). Their faces are per (x, z) across
  the finger (`_section_xz`, exact on each convex hull), as they are narrower than the pads' band.

Everything is in the TCP frame: x across the finger, y = finger opening axis, z = approach (+ toward
the fingertips). Numbers the model can't give (pad length, the real reading's offset, where the
closing centre really is) are in configs/robots/<profile>_gripper_calib.json.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import ROBOT_CONFIG_DIR, EmbodimentProfile

log = logging.getLogger(__name__)

Z_LO, Z_HI, Z_STEP = -0.080, 0.030, 0.001  # m: the TCP-z band the profile covers (palm side .. beyond the tips)
R_STEP = 0.0025  # m between tabulated openings (linear in between)
BACK_STEP = 0.002  # m: the grasp point is backed out of the hand in these steps
BACK_MAX = 0.040  # m: at most this far (further and the pads hardly hold anything)
WIDE_TOL = 0.005  # m: the fingers must meet the item where it's within this of its widest
# The hold line (calib hold_depth_m): the item must already be at its widest (within HOLD_WIDE_TOL) that far behind
# the closed fingertips -- nothing wider in front of it, where a squeeze pushes it out of the hand (_out_front). A
# round item that misses it goes deeper into the hand, at most PUSH_MAX past the planned grasp point.
HOLD_WIDE_TOL = 0.001  # m (the bands' own resolution: 1 mm steps, 2 mm surface samples)
HOLD_SLAB = 0.004  # m either side of the grasp's centre line (TCP x) the hold line reads the item's width on
PUSH_MAX = 0.030  # m
EDGE_ZONE = 0.004  # m: a first touch this close to the item's end nearest the palm is on that end's edge
FACES_MEMO = 256  # stacked face tables FingerProfile.faces_at keeps
DILATE = 1  # profile bands (1 mm each) an item sample also counts for, either side
LINK_MOVES_M = 0.0005  # m: a gripper body whose points move more than this from shut to wide open is a finger link
LINK_X_STEP = 0.002  # m between the finger links' face lines across the finger (TCP x)


# What each calibration entry means when the file doesn't give it (or gives null / []): the value the code then
# uses, and that value's provenance. Every such use is explicit (calib_value / calib_status), never a silent 0.
CALIB_DEFAULTS: Dict[str, Tuple[object, str]] = {
    "pad_len_m": (0.015, "default (no calib file): the OmniPicker reviewer estimate 2026-12-03"),
    "pad_tol_m": (0.0015, "default (no calib file)"),
    "pad_min_engage_m": (0.008, "default (no calib file)"),
    "hold_depth_m": (0.0, "default (no calib file): no hold line"),
    "side_min_m": (0.005, "default (no calib file)"),
    "sigma_k": (2.0, "default (no calib file)"),
    "stall_sigma_m": (0.002, "default (no calib file)"),
    "reading_offset_real_m": (0.0, "unmeasured"),
    "reading_offset_real_sd_m": (0.0, "unmeasured"),
    "centre_offset_m": ([], "unmeasured"),
    "free_air_settle_err_m": (None, "unmeasured"),
    "tracking_floor_m": (0.0, "unmeasured"),
    "sag_residual_k": (None, "unmeasured"),
}
_UNSET_IS_NONE = ("reading_offset_real_m", "free_air_settle_err_m", "sag_residual_k")


@lru_cache(maxsize=4)
def calibration(profile_id: str = "agibot_g2_omnipicker") -> Dict:
    """The gripper calibration file for this profile (CALIB_DEFAULTS where there is none: logged loudly once -- a
    new gripper must not silently run on the OmniPicker's numbers). Unset robot-day entries stay None / [] here;
    `calib_value` reads them with their documented default and provenance."""
    out = {k: (None if k in _UNSET_IS_NONE else v) for k, (v, _) in CALIB_DEFAULTS.items()}
    out["provenance"] = {}
    p = ROBOT_CONFIG_DIR / f"{profile_id}_gripper_calib.json"
    if p.exists():
        out.update({k: v for k, v in json.loads(p.read_text()).items() if not k.startswith("_")})
    else:
        log.warning("gripper calibration %s missing: the finger fit, stall and pre-close gates run on the "
                    "OmniPicker defaults (fingers.CALIB_DEFAULTS)", p)
        out["provenance"] = {k: why for k, (_, why) in CALIB_DEFAULTS.items()}
    return out


def calib_value(profile: EmbodimentProfile, key: str) -> Tuple[object, str]:
    """(value, provenance) of one calibration entry: the file's, else the documented default (CALIB_DEFAULTS) with
    its provenance ('unmeasured' for the robot-day entries) -- explicit, so a log line can say which it was."""
    cal = calibration(_calib_id(profile))
    v = cal.get(key)
    prov = (cal.get("provenance") or {}).get(key)
    if v is None or (isinstance(v, list) and not v):
        dv, dprov = CALIB_DEFAULTS.get(key, (None, "unmeasured"))
        return dv, prov or dprov
    return v, prov or "file (no provenance given)"


def calib_status(profile: EmbodimentProfile) -> List[Dict]:
    """Self-check S6 (gripper half): every calibration entry with its value and provenance, and whether it rests on
    a measurement, a fit or a design choice ('ok') or is still an estimate / unmeasured / a code default ('warn'). The
    real-run preflight (roplay.motion.preflight) prints the warn rows loudly."""
    rows = []
    for k in CALIB_DEFAULTS:
        v, prov = calib_value(profile, k)
        p = str(prov).lower()
        weak = any(w in p for w in ("unmeasured", "estimate", "default", "no provenance"))  # (design values: policy, ok)
        rows.append({"key": k, "value": v, "provenance": prov, "state": "warn" if weak else "ok"})
    return rows


def _calib_id(profile: EmbodimentProfile) -> str:
    return profile.embodiment_id  # configs/robots/<embodiment_id>_gripper_calib.json


def centre_offset(profile: EmbodimentProfile, reading: float) -> float:
    """Calibration hook: how far (m, along TCP +y) the closing centre between the pads sits off where
    the model puts it, at this width reading. Unmeasured (calib centre_offset_m empty, 12-08): 0 by
    CALIB_DEFAULTS, provenance 'unmeasured' (calib_status lists it)."""
    tab, _ = calib_value(profile, "centre_offset_m")
    if not tab:
        return 0.0
    tab = sorted((float(a), float(b)) for a, b in tab)
    xs, ys = [a for a, _ in tab], [b for _, b in tab]
    return float(np.interp(reading, xs, ys))


def reading_offset(profile: EmbodimentProfile, real: bool) -> float:
    """Calibration hook: what the backend's width reading adds to the twin's at the same finger pose. 0 in the
    twin (by definition). The real robot: calib reading_offset_real_m (fitted +4.7 mm on the 12-05 real grips,
    applied 12-08); unset = 0 with provenance 'unmeasured' (calib_value)."""
    if not real:
        return 0.0
    v, _ = calib_value(profile, "reading_offset_real_m")
    return float(v)


def _section(V: np.ndarray, z: np.ndarray, sign: float) -> np.ndarray:
    """For a convex hull with vertices V (TCP frame): at each height z, the smallest sign*y over its
    cross-section (inf where the hull doesn't reach that height). Every point of the section lies on
    a segment between two vertices, and its extreme is on a hull edge: the min over all vertex pairs
    is exact."""
    i, j = np.triu_indices(len(V), 1)
    za, zb = V[i, 2], V[j, 2]
    ya, yb = sign * V[i, 1], sign * V[j, 1]
    lo, hi = np.minimum(za, zb), np.maximum(za, zb)
    out = np.full(len(z), np.inf)
    # every height at once (12-12; it was one height at a time): the same numbers per edge and height, each edge
    # that doesn't reach a height counted as inf there, so each height's smallest is the one the loop found
    dz = zb - za
    flat = np.abs(dz) <= 1e-12
    den = np.where(flat, 1.0, dz)
    dy = yb - ya
    ends = np.where(flat, np.minimum(ya, yb), np.inf)  # a flat (constant-z) edge in the slice: both its ends count
    z = np.asarray(z, float)
    step = max(1, 2_000_000 // max(1, len(za)))  # heights per block (memory)
    for k0 in range(0, len(z), step):
        zk = z[k0:k0 + step, None]
        m = (lo <= zk) & (hi >= zk)
        t = np.where(flat, 0.0, (zk - za) / den)
        y = np.minimum(ya + t * dy, ends)
        out[k0:k0 + step] = np.where(m, y, np.inf).min(1, initial=np.inf)
    return out


def pad_bodies(model: mujoco.MjModel, arm: str) -> list:
    """The finger bodies: those carrying the gripper's fingertip sites."""
    s = "r" if arm.startswith("r") else "l"
    return sorted({int(model.site_bodyid[i]) for i in range(model.nsite) if model.site(i).name.startswith(f"gripper_{s}_tip")})


def link_bodies(model: mujoco.MjModel, profile: EmbodimentProfile, arm: str, pads: Sequence[int]) -> list:
    """The finger's other links that close around an item with the pads: this arm's gripper bodies (gripper_{r|l}_*)
    with collision geometry, not a pad body, that move against the TCP as the gripper opens (the OmniPicker: each
    finger's link1 / link2 / link3 -- link2, the middle link, sits ~18 mm off the closing centre 30-70 mm in from the
    tips at every opening). The palm and the wrist camera don't move with the opening: the ghost check has them."""
    from roplay.motion.stance import set_gripper

    s = "r" if arm.startswith("r") else "l"
    ee = profile.arms[arm].end_effector
    site = model.site(f"{ee}_tcp").id
    cand = sorted({int(model.geom_bodyid[g]) for g in range(model.ngeom)
                   if (model.geom_contype[g] or model.geom_conaffinity[g])
                   and model.body(int(model.geom_bodyid[g])).name.startswith(f"gripper_{s}_")} - set(pads))
    if not cand:
        return []
    d = mujoco.MjData(model)
    seen = []
    for r in (0.0, profile.end_effectors[ee].max_width_m):
        set_gripper(model, d.qpos, profile, ee, float(r))
        mujoco.mj_kinematics(model, d)
        seen.append([finger_vertices(model, d, b, site) for b in cand])
    return [b for b, a, z in zip(cand, *seen, strict=True)
            if len(a) and float(np.abs(a - z).max()) > LINK_MOVES_M]


def _geom_vertices(model: mujoco.MjModel, data: mujoco.MjData, g: int, site: int) -> np.ndarray:
    """One collision geom as points in the TCP frame (a mesh's vertices -- MuJoCo collides with their convex hull --;
    a primitive by its box corners)."""
    p, R = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    Rg = data.geom_xmat[g].reshape(3, 3)
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        k = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k] + model.mesh_vertnum[k]]
    else:
        h = model.geom_rbound[g] if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else None
        sz = np.full(3, h) if h is not None else np.array(model.geom_size[g][:3], float)
        if model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            sz = np.array([sz[0], sz[0], sz[1] + (sz[0] if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
        v = np.array([[sx, sy, sz_] for sx in (-sz[0], sz[0]) for sy in (-sz[1], sz[1]) for sz_ in (-sz[2], sz[2])])
    return (data.geom_xpos[g] + v @ Rg.T - p) @ R


def _body_geoms(model: mujoco.MjModel, body: int) -> list:
    return [g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == body and (model.geom_contype[g] or model.geom_conaffinity[g])]


def finger_vertices(model: mujoco.MjModel, data: mujoco.MjData, body: int, site: int) -> np.ndarray:
    """A finger body's collision geometry as points in the TCP frame (mesh vertices; primitives by
    their box corners)."""
    pts = [_geom_vertices(model, data, g, site) for g in _body_geoms(model, body)]
    return np.vstack(pts) if pts else np.zeros((0, 3))


def _section_xz(V: np.ndarray, x: np.ndarray, z: np.ndarray, sign: float) -> np.ndarray:
    """For the convex hull of V (TCP frame): on each line along y at (x[i], z[k]), the smallest sign*y inside the hull
    (inf where the line misses it) -- exact: the hull's half-spaces n.p + d <= 0 bound the line's y from both sides."""
    from scipy.spatial import ConvexHull

    out = np.full((len(x), len(z)), np.inf)
    ix = np.flatnonzero((x >= V[:, 0].min() - 1e-9) & (x <= V[:, 0].max() + 1e-9))  # (only the lines it can meet)
    iz = np.flatnonzero((z >= V[:, 2].min() - 1e-9) & (z <= V[:, 2].max() + 1e-9))
    if not len(ix) or not len(iz):
        return out
    eq = ConvexHull(V).equations  # (F, 4): n.p + d <= 0 inside
    X, Z = np.meshgrid(x[ix], z[iz], indexing="ij")
    c = -(eq[:, 3][None, None, :] + X[..., None] * eq[:, 0] + Z[..., None] * eq[:, 2])  # n_y * y <= c
    ny = eq[:, 1]
    up, lo, flat = ny > 1e-9, ny < -1e-9, np.abs(ny) <= 1e-9
    y_hi = np.min(np.where(up, c / np.where(up, ny, 1.0), np.inf), axis=-1)
    y_lo = np.max(np.where(lo, c / np.where(lo, ny, 1.0), -np.inf), axis=-1)
    hit = (y_lo <= y_hi) & np.all(np.where(flat, c >= -1e-12, True), axis=-1)
    out[np.ix_(ix, iz)] = np.where(hit, y_lo if sign > 0 else -y_hi, np.inf)
    return out


class FingerProfile:
    """Finger faces vs opening and depth for one arm's parallel gripper (see the module doc).

    pos[i, k] / neg[i, k]: at opening readings[i] and TCP depth z[k], the distance from the TCP's
    y = 0 plane to the +y / -y finger's face (inf where that finger has nothing at that depth).
    tip[i]: the fingertips' TCP z (the furthest finger point along the approach)."""

    def __init__(self, model: mujoco.MjModel, profile: EmbodimentProfile, arm: str):
        from roplay.motion.stance import set_gripper

        self.profile, self.arm = profile, arm
        ee = profile.arms[arm].end_effector
        self.spec = profile.end_effectors[ee]
        cal = calibration(_calib_id(profile))
        self.pad_len = float(cal["pad_len_m"])
        self.pad_tol = float(cal["pad_tol_m"])
        self.pad_min_engage = float(cal["pad_min_engage_m"])
        self.hold_depth = float(cal.get("hold_depth_m") or 0.0)
        self.push_max = PUSH_MAX
        self.z = np.arange(Z_LO, Z_HI + 1e-9, Z_STEP)
        self.readings = np.arange(0.0, self.spec.max_width_m + 1e-9, R_STEP)
        if self.readings[-1] < self.spec.max_width_m - 1e-6:
            self.readings = np.append(self.readings, self.spec.max_width_m)
        d = mujoco.MjData(model)
        site = model.site(f"{ee}_tcp").id
        bodies = pad_bodies(model, arm)
        if len(bodies) != 2:  # (MOT-53: a renamed fingertip site left no faces and every fit failed "not between the fingers")
            raise ValueError(f"{arm}: expected the 2 finger bodies carrying gripper_{{r|l}}_tip* sites, found {len(bodies)}")
        self.pos = np.full((len(self.readings), len(self.z)), np.inf)
        self.neg = np.full_like(self.pos, np.inf)
        self.tip = np.zeros(len(self.readings))
        xs = []
        # the finger's other links (link_bodies: the OmniPicker's middle link2 and the linkage) close around the item
        # with the pads but must not press into it (the twin's gate lets only the fingertip bodies). Their faces per
        # (x, z): lpos[i, j, k] / lneg[i, j, k] at reading i, TCP x = self.lx[j], z = self.z[k] -- across the finger
        # too, as the links are not as wide as the pads' band (link2 +-25 mm, link3 +-6 mm) and a turned box's corner
        # beside them is not in their way
        self.links = link_bodies(model, profile, arm, bodies)
        self.link_names = [model.body(b).name for b in self.links]
        lgeoms = [(g, b) for b in self.links for g in _body_geoms(model, b)]
        if lgeoms:
            set_gripper(model, d.qpos, profile, ee, float(self.readings[-1]))
            mujoco.mj_kinematics(model, d)
            lx = max(float(np.abs(_geom_vertices(model, d, g, site)[:, 0]).max()) for g, _ in lgeoms)
            self.lx = np.arange(-math.ceil(lx / LINK_X_STEP), math.ceil(lx / LINK_X_STEP) + 1) * LINK_X_STEP
        else:
            self.lx = np.zeros(1)
        self.lpos = np.full((len(self.readings), len(self.lx), len(self.z)), np.inf)
        self.lneg = np.full_like(self.lpos, np.inf)
        for i, r in enumerate(self.readings):
            set_gripper(model, d.qpos, profile, ee, float(r))
            mujoco.mj_kinematics(model, d)
            tips = []
            for b in bodies:
                V = finger_vertices(model, d, b, site)
                if not len(V):
                    continue
                sign = 1.0 if float(V[:, 1].mean()) > 0 else -1.0
                face = _section(V, self.z, sign)
                if sign > 0:
                    self.pos[i] = np.minimum(self.pos[i], face)
                else:
                    self.neg[i] = np.minimum(self.neg[i], face)
                tips.append(float(V[:, 2].max()))
                xs.append(float(np.abs(V[:, 0]).max()))
            self.tip[i] = min(tips) if tips else 0.0
            for b in self.links:
                sign = 1.0 if float(finger_vertices(model, d, b, site)[:, 1].mean()) > 0 else -1.0
                arr = self.lpos if sign > 0 else self.lneg
                for g in _body_geoms(model, b):
                    arr[i] = np.minimum(arr[i], _section_xz(_geom_vertices(model, d, g, site), self.lx, self.z, sign))
        self.x_half = max(xs) if xs else 0.01
        zr = [float(np.min(self.tip)), float(np.max(self.tip))]
        if zr[1] > Z_HI or zr[0] < Z_LO:  # (MOT-52: a longer finger than the band covers would be cut silently)
            log.warning("finger tips at TCP z %.3f..%.3f m: outside the profiled band %.3f..%.3f m", zr[0], zr[1], Z_LO, Z_HI)

    # --- lookups -----------------------------------------------------------------------
    def _row(self, arr: np.ndarray, r: float) -> np.ndarray:
        r = float(np.clip(r, self.readings[0], self.readings[-1]))
        i = min(len(self.readings) - 2, int(np.searchsorted(self.readings, r, side="right")) - 1)
        f = (r - self.readings[i]) / (self.readings[i + 1] - self.readings[i])
        a, b = arr[i], arr[i + 1]
        with np.errstate(invalid="ignore"):
            out = a + f * (b - a)
        return np.where(np.isinf(a) | np.isinf(b), np.inf, out)

    def faces(self, r: float) -> Tuple[np.ndarray, np.ndarray]:
        """(+y face, -y face) distance at every self.z, opening reading r."""
        return self._row(self.pos, r), self._row(self.neg, r)

    def faces_at(self, rs) -> Tuple[np.ndarray, np.ndarray]:
        """faces() at each reading in `rs`, stacked (len(rs) x len(z)); the very same numbers, memoized
        per list of readings (the fit scans the same few lists -- the openings up to a width, the closing
        steps from an opening -- thousands of times). Read-only."""
        memo = self.__dict__.setdefault("_faces_memo", {})
        key = np.asarray(rs, float).tobytes()
        got = memo.get(key)
        if got is None:
            rows = [self.faces(float(r)) for r in rs]
            got = (np.array([p for p, _ in rows]).reshape(len(rows), len(self.z)),
                   np.array([n for _, n in rows]).reshape(len(rows), len(self.z)))
            got[0].flags.writeable = got[1].flags.writeable = False
            if len(memo) >= FACES_MEMO:  # (a few dozen in a rehearsal; bounded all the same: ~0.4 MB each)
                memo.clear()
            memo[key] = got
        return got

    def link_faces(self, r: float) -> Tuple[np.ndarray, np.ndarray]:
        """faces() of the finger's other links (link_bodies) at reading r: inf where they have nothing."""
        return self._row(self.lpos, r), self._row(self.lneg, r)

    def tip_z(self, r: float) -> float:
        return float(np.interp(r, self.readings, self.tip))

    def centre_y(self, r: float) -> float:
        """Where (TCP y) the pads' closing centre is at reading r: midway between the two pad faces,
        averaged over the pad length (the twin's linkage puts it a few mm off the TCP)."""
        p, n = self.faces(r)
        tip = self.tip_z(r)
        pad = (self.z >= tip - self.pad_len) & (self.z <= tip) & np.isfinite(p) & np.isfinite(n)
        if not pad.any():
            return 0.0
        return float(np.mean((p[pad] - n[pad]) / 2.0))

    def gap(self, r: float, depth_from_tip: float) -> float:
        """Distance between the faces `depth_from_tip` m in from the fingertips (diagnostics)."""
        p, n = self.faces(r)
        k = int(np.argmin(np.abs(self.z - (self.tip_z(r) - depth_from_tip))))
        return float(p[k] + n[k])


_PROFILES: Dict[Tuple[str, str], FingerProfile] = {}


def finger_profile(model: mujoco.MjModel, profile: EmbodimentProfile, arm: str) -> FingerProfile:
    """Cached per robot and arm (the gripper's geometry doesn't change with the scene)."""
    key = (profile.embodiment_id, arm)
    if key not in _PROFILES:
        _PROFILES[key] = FingerProfile(model, profile, arm)
    return _PROFILES[key]


# --- the item ---------------------------------------------------------------------------------
def item_points(center, extents: Sequence[float], yaw: Optional[float], step: float = 0.002,
                roundness: Optional[Sequence[float]] = None) -> np.ndarray:
    """Surface points of an upright item (frame of `center`): a box (yaw given) or, yaw None, an
    upright cylinder of diameter extents[0]; with `roundness` (e1, e2) an upright superquadric of that
    full size, turned by yaw (sim/superquadric.py: the eyes' shape between the two and a blob).
    extents: full x / y / z."""
    c = np.asarray(center, float)
    ex = np.asarray(extents, float)
    if roundness is not None:
        from roplay.sim.superquadric import surface_grid

        pts = surface_grid(ex / 2, float(roundness[0]), float(roundness[1]), step)
        cy, sy = math.cos(yaw or 0.0), math.sin(yaw or 0.0)
        return pts @ np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]).T + c
    hz = ex[2] / 2
    nz = max(2, int(math.ceil(ex[2] / step)) + 1)
    zs = np.linspace(-hz, hz, nz)
    if yaw is None:
        rad = float(max(ex[0], ex[1])) / 2
        na = max(24, int(math.ceil(2 * math.pi * rad / step)))
        a = np.linspace(0, 2 * math.pi, na, endpoint=False)
        ring = np.stack([rad * np.cos(a), rad * np.sin(a)], axis=1)
        side = np.array([[x, y, z] for z in zs for x, y in ring])
        rr = np.linspace(0, rad, max(2, int(math.ceil(rad / step)) + 1))
        disk = np.array([[r_ * math.cos(t), r_ * math.sin(t)] for r_ in rr for t in a])
        caps = np.vstack([np.c_[disk, np.full(len(disk), z)] for z in (-hz, hz)])
        pts = np.vstack([side, caps])
    else:
        hx, hy = ex[0] / 2, ex[1] / 2
        gx = np.linspace(-hx, hx, max(2, int(math.ceil(ex[0] / step)) + 1))
        gy = np.linspace(-hy, hy, max(2, int(math.ceil(ex[1] / step)) + 1))
        faces = [np.array([[x, y, z] for x in gx for y in gy]) for z in (-hz, hz)]
        faces += [np.array([[x, y, z] for x in gx for z in zs]) for y in (-hy, hy)]
        faces += [np.array([[x, y, z] for y in gy for z in zs]) for x in (-hx, hx)]
        pts = np.vstack(faces)
        cy, sy = math.cos(yaw), math.sin(yaw)
        pts = pts @ np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]).T
    return pts + c


@dataclass
class Fit:
    open_m: float  # width reading to open to for the approach (the plan verifies the gripper this wide)
    back_m: float  # the grasp point moved this far back along the approach (the item less deep in the hand)
    stall_m: float  # reading the fingers should stall at with the pads on the item
    contact_z: float  # TCP z where they first touch it
    engage_m: float  # how much of the pads' length overlaps the item at contact
    side_m: float  # the side clearance asked for (each finger, every depth)
    slack_m: float  # the smallest side clearance it got (>= side_m)
    # how much wider (m) the item is in front of the hold line than on it, where that is kept (0: the line is met).
    # Only a grasp the floor holds back (back_min > 0) keeps it: deeper is refused anyway, so no depth meets the line
    # (fit_grip); the grasp search ranks it after the grips that meet it (grasp_search.W_BACK)
    out_front_m: float = 0.0


def _item_bands(fp: FingerProfile, pts_tcp: np.ndarray, centre_off: float = 0.0, back: float = 0.0):
    """Per profile z: the item's furthest point toward +y and toward -y within the finger's x span
    (-inf where the item isn't at that depth). back: the points moved this far along +z first (as
    `pts_tcp + [0, 0, back]`, the same numbers)."""
    P = pts_tcp[np.abs(pts_tcp[:, 0]) <= fp.x_half + 0.002]
    P = P + np.array([0.0, 0.0, back])
    k = np.round((P[:, 2] - fp.z[0]) / Z_STEP).astype(int)
    ok = (k >= 0) & (k < len(fp.z))
    ip = np.full(len(fp.z), -np.inf)
    ineg = np.full(len(fp.z), -np.inf)
    np.maximum.at(ip, k[ok], P[ok, 1] - centre_off)
    np.maximum.at(ineg, k[ok], -(P[ok, 1] - centre_off))
    # the item beyond the profile's far end (a tall item from above): as at its last band
    beyond = P[:, 2] > fp.z[-1]
    if beyond.any():
        ip[-1] = max(ip[-1], float((P[beyond, 1] - centre_off).max()))
        ineg[-1] = max(ineg[-1], float((-(P[beyond, 1] - centre_off)).max()))
    # the surface is sampled every ~2 mm: a band between two samples takes the wider neighbour
    # (a hair conservative on a slope, never a gap in the item)
    pad_ = DILATE
    ip = np.max(np.stack([np.roll(np.pad(ip, pad_, constant_values=-np.inf), s)[pad_:-pad_]
                          for s in range(-pad_, pad_ + 1)]), axis=0)
    ineg = np.max(np.stack([np.roll(np.pad(ineg, pad_, constant_values=-np.inf), s)[pad_:-pad_]
                            for s in range(-pad_, pad_ + 1)]), axis=0)
    return ip, ineg


def _fit_at(fp: FingerProfile, ip: np.ndarray, ineg: np.ndarray, side: float, max_open: float,
            memo: Optional[Dict] = None):
    """(Fit fields or None, why) for the item bands as they are (no backing out).

    The openings are scanned all at once (fp.faces_at) -- element for element the same arithmetic as
    one reading at a time, so the same answer to the last bit (tests/test_fingers.py checks it
    against the one-at-a-time scan). memo: a dict kept between calls on the same bands (fit_grip: per depth) --
    the slack per opening and the close from each opening don't depend on `side`, so the side clearances the
    planner relaxes through reuse them (the same numbers)."""
    present = np.isfinite(ip) & np.isfinite(ineg)
    if not present.any():
        return None, "the item isn't between the fingers"
    opening = None
    best_slack = -np.inf
    rs = fp.readings[: int(np.searchsorted(fp.readings > max_open + 1e-9, True))]  # up to the first over max_open
    if len(rs):
        slack = None if memo is None else memo.get(("slack", float(max_open)))
        if slack is None:
            P, N = fp.faces_at(rs)
            # only where the finger is (inf = nothing there) and the item is
            sp = np.where(present & np.isfinite(P), P - ip, np.inf)
            sn = np.where(present & np.isfinite(N), N - ineg, np.inf)
            slack = np.minimum(sp.min(axis=1), sn.min(axis=1))
            if memo is not None:
                memo[("slack", float(max_open))] = slack
        hit = np.flatnonzero(slack >= side)
        if len(hit):
            opening = float(rs[hit[0]])
        else:
            best_slack = max(best_slack, float(slack.max()))
    if opening is None:
        return None, f"no opening up to {max_open * 1e3:.0f} mm clears it by {side * 1e3:.0f} mm a side (best {best_slack * 1e3:.1f} mm)"
    if memo is None:
        return _close_from(fp, ip, ineg, present, opening)
    key = ("close", opening)
    if key not in memo:
        if "scan" not in memo:
            memo["scan"] = _close_scan(fp, ip, ineg, present)
        memo[key] = _close_from(fp, ip, ineg, present, opening, memo["scan"])
    f, why = memo[key]
    return (None if f is None else dict(f)), why


def _close_scan(fp: FingerProfile, ip: np.ndarray, ineg: np.ndarray, present: np.ndarray):
    """The closing steps (0.5 mm) from the widest tabulated reading on the 2.5 mm table grid down to shut, for these
    bands: (readings, S, any_both, smin, {tabulated reading: its step index}) -- _close_from's arrays, worked out once
    for every opening the side clearances pick (each a tabulated reading: its close is this scan's tail)."""
    top = float(fp.readings[np.flatnonzero(np.abs(fp.readings / R_STEP - np.round(fp.readings / R_STEP)) < 1e-6)[-1]])
    rc = np.arange(top, -1e-9, -0.0005)
    P, N = fp.faces_at(rc)
    both = present & np.isfinite(P) & np.isfinite(N)
    S = np.where(both, (P + N) - (ip + ineg), np.inf)
    at = {}
    for r in fp.readings:
        i = int(round((top - float(r)) / 0.0005))
        if 0 <= i < len(rc) and abs(rc[i] - float(r)) < 1e-9:
            at[float(r)] = i
    return rc, S, both.any(axis=1), S.min(axis=1), at


def _close_from(fp: FingerProfile, ip: np.ndarray, ineg: np.ndarray, present: np.ndarray, opening: float,
                scan=None):
    """_fit_at from the opening on: the pads beside the item open, and the close (where they first meet it). scan:
    _close_scan of the same bands (the closing steps from the widest tabulated reading; an opening on its grid
    closes along its tail)."""
    # open, the pads must already straddle the item (not hover past it and count on the tips curling
    # in as they close: that sweep is never checked)
    tip0 = fp.tip_z(opening)
    straddle = float((present & (fp.z >= tip0 - fp.pad_len) & (fp.z <= tip0 + Z_STEP)).sum() * Z_STEP)
    if straddle < fp.pad_min_engage - 1e-9:
        return None, f"open {opening * 1e3:.0f} mm, only {straddle * 1e3:.0f} mm of pad beside it"
    # closing from there: the first reading where the faces meet the item (centred between them)
    if scan is not None and opening in scan[4]:  # (the one scan from the widest reading, from this opening on)
        i0 = scan[4][opening]
        rc, S, any_both, smin = scan[0][i0:], scan[1][i0:], scan[2][i0:], scan[3][i0:]
    else:
        rc = np.arange(opening, -1e-9, -0.0005)
        P, N = fp.faces_at(rc)
        both = present & np.isfinite(P) & np.isfinite(N)
        S = np.where(both, (P + N) - (ip + ineg), np.inf)
        any_both = both.any(axis=1)
        smin = S.min(axis=1)
    met = np.flatnonzero(any_both & (smin <= 0.0))
    if not len(met):
        return None, "the fingers would close without touching it"
    j = int(met[0])
    earlier = np.flatnonzero(any_both[:j])
    prev = None if not len(earlier) else float(smin[earlier[-1]])
    r, s = rc[j], S[j]
    # interpolate the reading between the last step and this one
    r_c = float(r) if prev is None else float(r + 0.0005 * (-s.min()) / max(1e-9, prev - s.min()))
    k = int(np.argmin(s))
    tip = fp.tip_z(r_c)
    pad = (fp.z >= tip - fp.pad_len) & (fp.z <= tip + Z_STEP)
    pad_s = float(np.where(pad, s, np.inf).min())
    engage = float((pad & present).sum() * Z_STEP)
    on_pad = pad_s <= float(s.min()) + fp.pad_tol
    # the item's end nearest the palm: a first touch there is on its edge (a box's top edge
    # from above, its near edges from the side) -- a smooth face further along (a can's
    # side, deep in the hand) is a fine place for any part of the finger
    z_near = float(fp.z[np.argmax(present)])
    edge = float(fp.z[k]) <= z_near + EDGE_ZONE
    # and across (near) its widest: closing on a narrower chord of a round item (its near
    # half) pushes it out of the hand (a cup pinched off-centre tipped over, twin 2026-12-03)
    w = np.where(present, ip + ineg, -np.inf)
    narrow = float(w[k]) < float(w.max()) - WIDE_TOL
    return dict(open_m=opening, stall_m=r_c, contact_z=float(fp.z[k]), engage_m=engage,
                slack_m=None, on_pad=on_pad, edge=edge, narrow=narrow), ""


CELLS_PAD = int(math.ceil((BACK_MAX + PUSH_MAX) / Z_STEP)) + 2  # depth bands kept beyond the profile's either end


def _item_cells_raw(fp: FingerProfile, pts_tcp: np.ndarray, centre_off: float = 0.0):
    """The item's furthest points toward +y / -y per (x line, depth band) at no backing out, on the profile's depth
    bands widened by CELLS_PAD either side (so each depth the fit tries is a slice of it: _item_cells)."""
    j = np.round((pts_tcp[:, 0] - fp.lx[0]) / LINK_X_STEP).astype(int)
    n = len(fp.z) + 2 * CELLS_PAD
    k = np.clip(np.round((pts_tcp[:, 2] - fp.z[0]) / Z_STEP).astype(int) + CELLS_PAD, -1, n - 1)
    ok = (j >= 0) & (j < len(fp.lx)) & (k >= 0)
    ip = np.full((len(fp.lx), n), -np.inf)
    ineg = np.full_like(ip, -np.inf)
    np.maximum.at(ip, (j[ok], k[ok]), pts_tcp[ok, 1] - centre_off)
    np.maximum.at(ineg, (j[ok], k[ok]), -(pts_tcp[ok, 1] - centre_off))
    return ip, ineg


def _item_cells(fp: FingerProfile, pts_tcp: np.ndarray, centre_off: float = 0.0, back: float = 0.0, raw=None):
    """_item_bands on the finger links' (x, z) lines: per line (fp.lx[j], fp.z[k]) the item's furthest point toward +y
    and toward -y among its surface points within half a line step of it across (-inf where none), the item moved
    `back` along +z. raw: _item_cells_raw of the same points (else worked out here)."""
    sh = int(round(back / Z_STEP))
    if abs(sh) >= CELLS_PAD - 1:  # (further than the raw grid keeps: as if no raw was given)
        raw = _item_cells_raw(fp, pts_tcp + np.array([0.0, 0.0, back]), centre_off)
        sh = 0
    elif raw is None:
        raw = _item_cells_raw(fp, pts_tcp, centre_off)
    out = []
    for arr in raw:
        lo = CELLS_PAD - sh  # raw band of profile band 0
        a = arr[:, lo:lo + len(fp.z)].copy()
        a[:, -1] = np.maximum(a[:, -1], arr[:, lo + len(fp.z):].max(axis=1, initial=-np.inf))  # (past the far end: the last)
        d = DILATE  # (along z, as _item_bands: the surface is sampled every ~2 mm)
        a = np.max(np.stack([np.roll(np.pad(a, ((0, 0), (d, d)), constant_values=-np.inf), s, axis=1)[:, d:-d]
                             for s in range(-d, d + 1)]), axis=0)
        out.append(a)
    return out[0], out[1]


def _links_why(fp: FingerProfile, bands, cells, open_m: float, stall_m: float) -> str:
    """Why the finger's other links (link_bodies: the OmniPicker's middle link2 and the linkage) won't do with the item,
    '' when they will. bands: the item's _item_bands (the pads' depths), cells: its _item_cells (the links' lines), at
    the same depth. Open (`open_m`), each link keeps the ghost's touch gap (GHOST_TOUCH_GAP_M) from it on every line.
    Closing, the pads stall on it (`stall_m`) and push it to the middle between them (the fingers close together):
    there each link keeps half of `pad_tol` from it a side -- the pads sink that far into it under the squeeze (twin:
    the stall reads 1.2-1.4 mm under the first touch) and the twin's gate lets only the fingertip bodies press in
    (twin 12-15 bottle: link2 0.6-0.9 mm into a box's near vertical edges failed grips the pads-only fit had passed)
    -- and on the way down to the stall both sides together keep `pad_tol` (a link closing in ahead of the pads)."""
    if not fp.links:
        return ""
    from roplay.motion.shared import GHOST_TOUCH_GAP_M

    ip, ineg = bands
    cip, cin = cells
    lp, ln = fp.link_faces(open_m)
    there_p, there_n = np.isfinite(cip) & np.isfinite(lp), np.isfinite(cin) & np.isfinite(ln)
    open_slack = float(min(np.where(there_p, lp - cip, np.inf).min(), np.where(there_n, ln - cin, np.inf).min()))
    if open_slack < GHOST_TOUCH_GAP_M - 1e-9:
        return (f"open {open_m * 1e3:.0f} mm, the finger's links come {open_slack * 1e3:.1f} mm from it "
                f"(keep {GHOST_TOUCH_GAP_M * 1e3:.0f})")
    # at the stall, the item pushed to the middle between the pads (c: how far it moves toward +y)
    present = np.isfinite(ip) & np.isfinite(ineg)
    P, N = fp.faces(stall_m)
    sp = float(np.where(present & np.isfinite(P), P - ip, np.inf).min())
    sn = float(np.where(present & np.isfinite(N), N - ineg, np.inf).min())
    c = (sp - sn) / 2.0 if np.isfinite(sp) and np.isfinite(sn) else 0.0
    lp, ln = fp.link_faces(stall_m)
    a = float(min(np.where(np.isfinite(cip) & np.isfinite(lp), lp - cip - c, np.inf).min(),
                  np.where(np.isfinite(cin) & np.isfinite(ln), ln - cin + c, np.inf).min()))
    if a < fp.pad_tol / 2.0 - 1e-9:
        return (f"closing, the finger's links come {a * 1e3:.1f} mm from it at the stall (keep "
                f"{fp.pad_tol / 2.0 * 1e3:.2f} a side: the pads sink that far under the squeeze)")
    # on the way down: at every tabulated opening between the stall and the open (both sides together: where the item
    # sits between the fingers doesn't matter)
    s = np.inf
    k = np.flatnonzero((fp.readings > stall_m) & (fp.readings < open_m))
    if len(k):
        with np.errstate(invalid="ignore"):  # (inf - inf: nan where either side or the item has nothing)
            w = fp.lpos[k] + fp.lneg[k] - (cip + cin)[None]
        s = float(np.min(np.where(np.isfinite(w), w, np.inf)))
    if s < fp.pad_tol - 1e-9:
        return (f"closing, the finger's links close in on it ahead of the pads ({s * 1e3:.1f} mm for both sides, "
                f"keep {fp.pad_tol * 1e3:.1f})")
    return ""


def _out_front(fp: FingerProfile, pts_tcp: np.ndarray, centre_off: float, back: float, stall_m: float) -> float:
    """How much wider (m) the item is in front of the hold line than on it. The hold line: `hold_depth` behind the
    closed fingertips (at the reading `stall_m`), or where the item starts if that is deeper; the item's width there
    and in front of it (toward and past the tips) is read on the grasp's centre line (|TCP x| <= HOLD_SLAB: where
    the robot bench measured its depths, and what a tilted item's far corner across the finger can't stand in
    for). > HOLD_WIDE_TOL: its widest section sticks out past where the fingers hold it, and a squeeze pushes it out
    of the hand (twin 12-11: a can centred 23 mm in front of the fingertips, docs/research/can_slip_1211.md). A flat
    face is as wide on the line as in front of it (0): only items that widen toward the tips are held to it."""
    if fp.hold_depth <= 0:
        return 0.0
    P = pts_tcp[np.abs(pts_tcp[:, 0]) <= HOLD_SLAB]
    if not len(P):
        return 0.0
    k = np.clip(np.round((P[:, 2] + back - fp.z[0]) / Z_STEP).astype(int), 0, len(fp.z))  # (len: past the far end)
    pos = np.full(len(fp.z) + 1, -np.inf)
    neg = np.full(len(fp.z) + 1, -np.inf)
    np.maximum.at(pos, k, P[:, 1] - centre_off)
    np.maximum.at(neg, k, -(P[:, 1] - centre_off))
    d = DILATE  # (the surface is sampled every ~2 mm: a band between two samples takes the wider neighbour)
    pos = np.max(np.stack([np.roll(np.pad(pos, d, constant_values=-np.inf), s)[d:-d] for s in range(-d, d + 1)]), axis=0)
    neg = np.max(np.stack([np.roll(np.pad(neg, d, constant_values=-np.inf), s)[d:-d] for s in range(-d, d + 1)]), axis=0)
    w = pos + neg
    present = np.isfinite(w)
    kh = int(np.clip(np.searchsorted(fp.z, fp.tip_z(stall_m) - fp.hold_depth), 0, len(fp.z) - 1))
    kh = max(kh, int(np.argmax(present)))  # (the item starts deeper than the line: from where it starts)
    return max(0.0, float(w[kh:][present[kh:]].max()) - float(w[kh]))


def fit_grip(fp: FingerProfile, pts_tcp: np.ndarray, side: float, max_open: Optional[float] = None,
             back_max: float = BACK_MAX, centre_off: float = 0.0,
             bands: Optional[Dict] = None, back_min: float = 0.0) -> Tuple[Optional[Fit], str]:
    """The smallest opening + least backing-out for an item (surface points in the TCP frame at the
    planned grasp) such that every finger face clears it by `side` at every depth it reaches into
    the hand, and the pads (not the finger roots) meet it first when closing, with at least
    pad_min_engage of pad on it. (None, why) if no depth up to back_max works.
    bands: a dict to keep the item's bands in between calls on the same `pts_tcp` and `centre_off`
    (only `side` / `max_open` differ: the fit for each side clearance tried reuses them).
    back_min: back out at least this far (GrabPlanner: so the gripper keeps the planner's gap from what the item
    stands on -- deeper, the ghost check refuses the grip anyway); rounded up to the BACK_STEP grid."""
    if max_open is None:  # the widest the gripper can really be commanded to (shared.spec_max_opening: 0.1178 m on the G2)
        from roplay.motion.shared import spec_max_opening

        max_open = spec_max_opening(fp.spec)
    why = ""
    bands = {} if bands is None else bands
    b0 = BACK_STEP * math.ceil(max(0.0, back_min) / BACK_STEP - 1e-9)
    if b0 > back_max + 1e-9:
        return None, f"it would have to back out {b0 * 1e3:.0f} mm (more than {back_max * 1e3:.0f})"

    def at(back: float):
        b = bands.get(float(back))
        if b is None:  # TCP moved back along the approach (+): the item less deep; (-) deeper
            b = bands[float(back)] = _item_bands(fp, pts_tcp, centre_off, back)
        f, w = _fit_at(fp, b[0], b[1], side, max_open, bands.setdefault(("at", float(back)), {}))
        if f is not None:
            key = ("front", float(back), float(f["stall_m"]))
            if key not in bands:
                bands[key] = _out_front(fp, pts_tcp, centre_off, back, f["stall_m"])
            f["out_front"] = bands[key]
        return b, (f, w)

    def links(f, b, back: float) -> str:  # (_links_why, kept in `bands` as the rest)
        key = ("links", float(back), float(f["open_m"]), float(f["stall_m"]))
        if key not in bands:
            ck = ("cells", float(back))
            if ck not in bands:
                if "cells_raw" not in bands:
                    bands["cells_raw"] = _item_cells_raw(fp, pts_tcp, centre_off)
                bands[ck] = _item_cells(fp, pts_tcp, centre_off, back, bands["cells_raw"])
            bands[key] = _links_why(fp, b, bands[ck], f["open_m"], f["stall_m"])
        return bands[key]

    def fit(f, b, back: float, out_front: float = 0.0) -> Fit:
        p, n = fp.faces(f["open_m"])
        ip, ineg = b
        present = np.isfinite(ip) & np.isfinite(ineg)
        slack = float(min(np.where(present & np.isfinite(p), p - ip, np.inf).min(),
                          np.where(present & np.isfinite(n), n - ineg, np.inf).min()))
        return Fit(open_m=f["open_m"], back_m=float(back), stall_m=f["stall_m"], contact_z=f["contact_z"],
                   engage_m=f["engage_m"], side_m=side, slack_m=slack, out_front_m=float(out_front))

    shallow = ""  # set when a depth failed only because the item's widest stuck out in front of the hold line
    for back in np.arange(b0, back_max + 1e-9, BACK_STEP):
        b, (f, w) = at(back)
        if f is None:
            why = w
            continue
        if f["narrow"]:
            why = "the fingers would close on a narrower part of it than its widest (it squeezes out)"
            continue
        floor_bound = False
        if f["out_front"] > HOLD_WIDE_TOL:
            why = shallow = (f"its widest part sits in front of where the fingers hold ({f['out_front'] * 1e3:.0f} mm "
                             f"wider than {fp.hold_depth * 1e3:.0f} mm behind the tips): a squeeze pushes it out")
            if b0 <= 0:
                break  # backing out only moves it further out (deeper is tried below)
            # the gripper's gap to what the item stands on (back_min) holds it back here: no depth meets the line (a
            # deeper grasp is refused by the ghost check / IK anyway; 12-12 scorecard: a 40 mm ball on the table had
            # no side or top grip at all). Kept at the deepest the floor allows, with its shortfall (out_front_m),
            # ranked after the grips that meet the line; the rehearsal judges the hold
            floor_bound = True
        if not f["on_pad"] and f["edge"]:
            why = (f"closing, the finger roots meet it {-(f['contact_z'] - fp.tip_z(f['stall_m'])) * 1e3:.0f} mm "
                   f"in from the tips before the pads do")
            continue
        if f["engage_m"] < fp.pad_min_engage - 1e-9:
            why = f"only {f['engage_m'] * 1e3:.0f} mm of pad on it"
            break  # backing out further only leaves less
        lw = links(f, b, back)
        if lw:
            why = lw
            continue  # (backed out further, the item is less deep among the links)
        return fit(f, b, back, f["out_front"] if floor_bound else 0.0), ""
    if shallow and b0 <= 0:
        # the item goes deeper into the hand instead (the grasp point moved forward along the approach: a negative
        # back), as little as needed, while the open faces still clear it by `side` (not when back_min keeps the
        # gripper backed out for its gap to what the item stands on: deeper, the ghost check refuses it anyway)
        for back in -np.arange(BACK_STEP, fp.push_max + 1e-9, BACK_STEP):
            b, (f, w) = at(back)
            if f is None:
                break  # deeper only leaves the faces less room
            if f["narrow"] or f["out_front"] > HOLD_WIDE_TOL or (not f["on_pad"] and f["edge"]) \
                    or f["engage_m"] < fp.pad_min_engage - 1e-9:
                continue
            lw = links(f, b, back)
            if lw:
                shallow += f"; deeper, {lw}"
                break  # deeper only takes it further in among the links
            return fit(f, b, back), ""
        why = shallow + f" (and no deeper grasp up to {fp.push_max * 1e3:.0f} mm in clears it by {side * 1e3:.0f} mm a side)"
    return None, why


def side_clearance(profile: EmbodimentProfile, sigma_xy: Optional[float]) -> float:
    """Side clearance each open finger keeps from the item: k sigma of the item's position when
    perception gives one, never less than side_min_m."""
    cal = calibration(_calib_id(profile))
    s = float(cal["side_min_m"])
    if sigma_xy:
        s = max(s, float(cal["sigma_k"]) * float(sigma_xy))
    return s


def width_spread(pose_std: Optional[float], shape: str = "box") -> Optional[float]:
    """The item's WIDTH spread (1 sigma, m) implied by the eyes' position spread, from the eyes' own numbers
    (roplay.perception.eyes.physics.width_std: the shape's measured width spread, 12-11 mat capture, plus what the
    position spread carries over the shape's clean fit), not copied. shape: the item's fitted shape ("box" /
    "cylinder" / "superquadric"). None: the eyes gave no spread."""
    if not pose_std:
        return None
    try:
        from roplay.perception.eyes.physics import width_std
    except Exception:  # (the eyes not importable: all of it counts, the safe side for this gate)
        return float(pose_std)
    return width_std(shape, float(pose_std))


def stall_sigma(profile: EmbodimentProfile, width_std: Optional[float] = None, real: bool = False) -> float:
    """1 sigma of the stall reading vs the model's prediction: the larger of the item's width spread (perception,
    `width_spread`) and the calibration's model error; on the real robot the applied reading offset's own spread
    (reading_offset_real_sd_m) adds in quadrature."""
    cal = calibration(_calib_id(profile))
    s = max(float(cal["stall_sigma_m"]), float(width_std or 0.0))
    if real:
        sd, _ = calib_value(profile, "reading_offset_real_sd_m")
        s = math.hypot(s, float(sd or 0.0))
    return s
