"""Materials and floors for the nav sim bench's worlds (sim2-world, 12-22): what a surface does to the two Livox
Mid-360 LiDARs (905 nm ToF) and the head Orbbec Gemini 335Lg (active stereo, IR projector + passive texture), and what
a floor does to the wheels. Every number is a RANGE with its source class:

- `published`: a spec sheet or a paper says so (the link is in SOURCES);
- `measured`: fitted on the robot's own recordings (floor_card's noise model, 12-17);
- `guess`: no data yet -- swept across its range so a nav change must hold over all of it. The "materials walk" on the
  next robot day (glass door, mirror, black bin, black chair legs, glossy tile, carpet, a rug lip; watch_rec with the
  GDK's reflectivity byte) is what replaces these.

A scene samples one value per parameter (`sample_params(rng, severity)`): `severity` in [0, 1] puts every parameter at
the same quantile of its range (plus a little jitter), so the scorecard can bucket by it.

Everything here is pure (numpy in, numpy out) except `MaterialFx`, which ties the table to a running HouseSim: its
`lidar(sim, hits)` is what `house_twin.HouseSim.apply_material` calls on each sweep (pass-through re-casts for glass,
one mirror bounce, dropout), and `depth(pts, ...)` post-processes the head depth points the floor watch gets.

Material ids (`MATERIALS` order) are stable: a scene's `material` strings map to these ints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --- the table ---------------------------------------------------------------------------------------------------------
MATERIALS: Tuple[str, ...] = ("matte", "wood", "carpet", "glossy", "dark", "glass", "mirror", "metal", "sunlit")
MAT_ID: Dict[str, int] = {m: i for i, m in enumerate(MATERIALS)}

SOURCES = {
    "mid360": "https://www.livoxtech.com/mid-360/specs (40 m @ 10 %, 70 m @ 80 % reflectivity; 0.1 m blind zone; "
              "range sd <= 2 cm @ 10 m; 905 nm; 200k pts/s, 10 Hz)",
    "glass_lidar": "Foster et al. ICRA 2013 (VisAGGE, https://web.eecs.umich.edu/~kuipers/papers/Foster-icra-13.pdf); "
                   "Tibebu et al. Sensors 2021 (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8038001/); Li et al. "
                   "2024 (https://arxiv.org/pdf/2406.10494): glass returns only near normal incidence, most passes",
    "mirror_lidar": "3DRef (https://arxiv.org/pdf/2403.06538): mirror/glass direct returns at near-normal incidence, "
                    "else reflected (phantom) points; Li et al. 2024 (above)",
    "gemini335l": "https://www.orbbec.com/products/stereo-vision-camera/gemini-335l/ (0.17-20 m, optimal 0.25-6 m; "
                  "active + passive stereo, rated indoor/outdoor; accuracy varies with lighting and the target)",
    "floor_card": "roplay/runtime/navigation/floor_card.py (robot 12-17 frames: noise 2 mm z^2.3, 10 % holes; dark "
                  "floor 0.5-0.9 holes and glossy -15..+25 % reflections are its scene guesses)",
    "carpet_drift": "iRobot US 9427875 (carpet drift: heading bias with the pile direction)",
}


@dataclass(frozen=True)
class Param:
    lo: float
    hi: float
    src: str  # published / measured / guess
    why: str = ""


# per material: the LiDAR and depth effects. Absent = no effect (a perfect diffuse return / the twin's normal depth).
#   lidar_hit_p0, lidar_hit_k : a ray that meets the surface returns from it with p = p0 * cos(incidence)^k; else it
#                               passes (glass) / reflects (mirror, metal ghost) / drops (dark, glossy grazing)
#   lidar_drop_r              : extra dropout per metre of range (dark: weak returns), on top of p
#   lidar_ghost               : share of the non-returned rays that come back as a one-bounce phantom (mirror-like)
#   depth_hole                : share of the head depth pixels on it that read nothing
#   depth_far                 : (glass / mirror) the pixels that do read come back this many times farther (see-through
#                               / the mirrored room) -- a range, sampled per pixel
#   depth_gloss_p             : share of pixels with a specular error of -15..+25 % (floor_card's glossy model)
#   depth_sigma_k             : the depth noise times this (sunlight: the projector washed out, passive matching)
TABLE: Dict[str, Dict[str, Param]] = {
    "matte": {},
    "wood": {"depth_gloss_p": Param(0.0, 0.03, "guess", "varnished wood: a few specular pixels")},
    "carpet": {},
    "glossy": {
        "lidar_hit_p0": Param(0.6, 1.0, "guess", "polished tile / epoxy: grazing rays mirror away"),
        "lidar_hit_k": Param(0.5, 2.0, "guess"),
        "lidar_ghost": Param(0.0, 0.10, "guess", "floor-reflection ghosts, below the floor (the band drops them)"),
        "depth_gloss_p": Param(0.03, 0.12, "guess", "floor_card glossy_floor: 8 %"),
    },
    "dark": {
        "lidar_hit_p0": Param(0.85, 1.0, "guess", "black matte ~2-5 % reflectivity; Mid-360 rated 40 m at 10 %: "
                              "indoors at < 5 m most returns survive"),
        "lidar_hit_k": Param(0.0, 1.0, "guess"),
        "lidar_drop_r": Param(0.0, 0.04, "guess", "per m"),
        "depth_hole": Param(0.5, 0.9, "guess", "IR absorbed: floor_card dark_floor 0.5-0.9"),
    },
    "glass": {
        "lidar_hit_p0": Param(0.2, 0.7, "published", "returns only near normal incidence (glass_lidar)"),
        "lidar_hit_k": Param(8.0, 40.0, "guess", "cos^k: k 8 ~ +-25 deg, k 40 ~ +-11 deg half-width"),
        "depth_hole": Param(0.3, 0.8, "guess", "active stereo on glass: holes, else the room behind (gemini335l)"),
        "depth_far": Param(1.0, 1.0, "guess", "see-through: the twin hides glass from the depth render, so what "
                           "reads is what is behind (1.0 = no extra scaling)"),
    },
    "mirror": {
        "lidar_hit_p0": Param(0.1, 0.5, "published", "mirror_lidar: direct only near normal"),
        "lidar_hit_k": Param(8.0, 40.0, "guess"),
        "lidar_ghost": Param(0.7, 0.98, "published", "the rest come back from the mirrored room (mirror_lidar)"),
        "depth_hole": Param(0.1, 0.5, "guess"),
        "depth_far": Param(1.3, 2.5, "guess", "the mirrored room's depth, as a range scale"),
    },
    "metal": {
        "lidar_hit_p0": Param(0.7, 1.0, "guess", "brushed / painted metal: mostly diffuse"),
        "lidar_hit_k": Param(0.5, 3.0, "guess"),
        "lidar_ghost": Param(0.0, 0.2, "guess"),
        "depth_hole": Param(0.0, 0.3, "guess"),
        "depth_gloss_p": Param(0.0, 0.1, "guess"),
    },
    "sunlit": {
        "depth_hole": Param(0.3, 0.7, "guess", "sun washes out the IR pattern; plain floor has no texture"),
        "depth_sigma_k": Param(1.5, 3.0, "guess"),
    },
}

# --- floors ------------------------------------------------------------------------------------------------------------
# kind -> the sensor material of its surface and the wheel effects (the bench's base: fake_vendor + simbench_world):
#   brake_k  : the measured stop (Knobs.brake 0.5 m/s^2, robot room's floor) times this
#   gain     : the base drives this x the commanded twist (velocity mode: slip / rolling resistance)
#   odom     : TF odometry reads this x the true distance (wheel slip, a carpet's give)
#   yaw_drift: odometry's heading rate error, a share of the true yaw rate (carpet drift, carpet_drift)
# all `guess` (no wheel data on these floors; the 0.15 s twist lag stays as measured)
FLOORS: Dict[str, Dict] = {
    "wood": {"material": "wood", "brake_k": (0.9, 1.1), "gain": (0.97, 1.0), "odom": (0.99, 1.01),
             "yaw_drift": (-0.01, 0.01)},
    "tile": {"material": "glossy", "brake_k": (0.75, 1.0), "gain": (0.95, 1.0), "odom": (0.98, 1.01),
             "yaw_drift": (-0.02, 0.02)},
    "carpet": {"material": "carpet", "brake_k": (1.0, 1.3), "gain": (0.92, 1.0), "odom": (0.96, 1.02),
               "yaw_drift": (-0.05, 0.05)},
    "rug": {"material": "carpet", "brake_k": (0.95, 1.25), "gain": (0.92, 1.0), "odom": (0.96, 1.02),
            "yaw_drift": (-0.05, 0.05)},
    "dark": {"material": "dark", "brake_k": (0.9, 1.1), "gain": (0.97, 1.0), "odom": (0.99, 1.01),
             "yaw_drift": (-0.01, 0.01)},
    "glossy": {"material": "glossy", "brake_k": (0.7, 0.95), "gain": (0.94, 1.0), "odom": (0.98, 1.01),
               "yaw_drift": (-0.02, 0.02)},
    "concrete": {"material": "matte", "brake_k": (0.95, 1.1), "gain": (0.98, 1.0), "odom": (0.99, 1.01),
                 "yaw_drift": (-0.01, 0.01)},
}
FLOOR_SRC = "guess"


def _q(lo: float, hi: float, severity: float, rng) -> float:
    """A value at `severity`'s quantile of [lo, hi] with +-0.15 jitter (severity 0: the kind end, 1: the harsh end)."""
    u = float(np.clip(severity + rng.normal(0.0, 0.15), 0.0, 1.0))
    return lo + (hi - lo) * u


def _harsh_end(mat: str, key: str) -> bool:
    """True: higher values are harsher (all but the return probability p0: a lower p0 is harsher; a higher k narrows
    glass's near-normal window and loses more grazing rays elsewhere)."""
    return key != "lidar_hit_p0"


def sample_params(rng, severity: float = 0.5) -> Dict[str, Dict[str, float]]:
    """One scene's material parameters: {material: {param: value}}."""
    out: Dict[str, Dict[str, float]] = {}
    for mat, ps in TABLE.items():
        out[mat] = {}
        for key, p in ps.items():
            s = severity if _harsh_end(mat, key) else 1.0 - severity
            out[mat][key] = _q(p.lo, p.hi, s, rng)
    return out


def sample_floor(kind: str, rng, severity: float = 0.5) -> Dict[str, float]:
    """One floor's wheel effects (brake_k low, gain low, odom / yaw drift away from 1 / 0 are harsh)."""
    f = FLOORS[kind]
    lo, hi = f["brake_k"]
    gl, gh = f["gain"]
    return {"brake_k": _q(hi, lo, severity, rng), "gain": _q(gh, gl, severity, rng),
            "odom": float(rng.uniform(*f["odom"])), "yaw_drift": float(rng.uniform(*f["yaw_drift"]))}


def table_rows() -> List[Dict]:
    """The table as rows (the report / docs)."""
    rows = []
    for mat, ps in TABLE.items():
        for key, p in ps.items():
            rows.append({"material": mat, "param": key, "lo": p.lo, "hi": p.hi, "src": p.src, "why": p.why})
    for kind, f in FLOORS.items():
        for key in ("brake_k", "gain", "odom", "yaw_drift"):
            rows.append({"material": f"floor:{kind}", "param": key, "lo": f[key][0], "hi": f[key][1], "src": FLOOR_SRC,
                         "why": ""})
    return rows


# --- pure effects --------------------------------------------------------------------------------------------------------
def lidar_outcome(mat_ids: np.ndarray, dist: np.ndarray, cos_inc: np.ndarray, params: Dict[str, Dict[str, float]],
                  rng) -> np.ndarray:
    """Per ray: 0 = a normal return, 1 = no return (dropout), 2 = passes through (re-cast beyond), 3 = one-bounce
    ghost (re-cast mirrored). `mat_ids` -1 = no hit (stays 0: the caller keeps it a miss)."""
    out = np.zeros(len(dist), np.int8)
    u = rng.random(len(dist))
    v = rng.random(len(dist))
    for mat, pr in params.items():
        if not pr or mat not in MAT_ID:
            continue
        m = mat_ids == MAT_ID[mat]
        if not m.any():
            continue
        c = np.clip(np.abs(cos_inc[m]), 0.0, 1.0)
        p = pr.get("lidar_hit_p0", 1.0) * c ** pr.get("lidar_hit_k", 0.0)
        p = p * np.clip(1.0 - pr.get("lidar_drop_r", 0.0) * dist[m], 0.0, 1.0)
        miss = u[m] >= p
        o = np.zeros(int(m.sum()), np.int8)
        if mat == "glass":
            o[miss] = 2
        else:
            ghost = miss & (v[m] < pr.get("lidar_ghost", 0.0))
            o[miss] = 1
            o[ghost] = 3
        out[m] = o
    return out


def depth_effect(mat_ids: np.ndarray, rng, params: Dict[str, Dict[str, float]]) -> Tuple[np.ndarray, np.ndarray,
                                                                                        np.ndarray]:
    """Per depth point: (keep mask, range scale, extra noise sigma factor). mat_ids -1 / matte: untouched."""
    n = len(mat_ids)
    keep = np.ones(n, bool)
    scale = np.ones(n)
    sig = np.ones(n)
    for mat, pr in params.items():
        if not pr or mat not in MAT_ID:
            continue
        m = mat_ids == MAT_ID[mat]
        k = int(m.sum())
        if not k:
            continue
        keep[m] &= rng.random(k) >= pr.get("depth_hole", 0.0)
        if "depth_far" in pr:
            hi = pr["depth_far"]
            scale[m] *= rng.uniform(min(1.0, hi), max(1.0, hi), k) if hi != 1.0 else 1.0
        gp = pr.get("depth_gloss_p", 0.0)
        if gp > 0:
            g = rng.random(k) < gp
            s = scale[m]
            s[g] *= 1.0 + rng.uniform(-0.15, 0.25, int(g.sum()))
            scale[m] = s
        if "depth_sigma_k" in pr:
            sig[m] = pr["depth_sigma_k"]
    return keep, scale, sig


# --- geometry helpers (pure) -------------------------------------------------------------------------------------------
def box_normal(local: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Outward normals (box-local) at points on a box's surface: the axis where |p| / half is largest."""
    r = np.abs(local) / np.maximum(half, 1e-9)
    ax = np.argmax(r, axis=1)
    n = np.zeros_like(local)
    n[np.arange(len(local)), ax] = np.sign(local[np.arange(len(local)), ax])
    return n


def reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    return d - 2.0 * np.sum(d * n, axis=1, keepdims=True) * n


@dataclass
class FloorRegion:
    """A floor patch (axis-aligned x0, x1, y0, y1) of a kind (FLOORS) or `sunlit` (a sensor-only overlay)."""
    kind: str
    rect: Tuple[float, float, float, float]

    def contains(self, x, y):
        x0, x1, y0, y1 = self.rect
        return (np.asarray(x) >= x0) & (np.asarray(x) <= x1) & (np.asarray(y) >= y0) & (np.asarray(y) <= y1)


def floor_material(regions: Sequence[FloorRegion], base_kind: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The sensor material id of the floor at each (x, y): the base floor, then the regions in order (later on top)."""
    out = np.full(np.shape(x), MAT_ID[FLOORS[base_kind]["material"]], np.int16)
    for r in regions:
        mat = "sunlit" if r.kind == "sunlit" else FLOORS[r.kind]["material"]
        out = np.where(r.contains(x, y), MAT_ID[mat], out)
    return out


def floor_kind_at(regions: Sequence[FloorRegion], base_kind: str, x: float, y: float) -> str:
    """The wheel floor kind under (x, y) (sunlit overlays don't change it)."""
    kind = base_kind
    for r in regions:
        if r.kind != "sunlit" and bool(r.contains(x, y)):
            kind = r.kind
    return kind


# --- tied to a running sim -----------------------------------------------------------------------------------------------
GLASS_GROUP = 3  # MuJoCo geom group the glass goes in: the default renders (groups 0-2) don't draw it -> see-through depth
MAX_GHOST_RAYS = 300  # per sweep: mirror bounces are cast one by one (mj_ray); more are subsampled (rest dropped)


class MaterialFx:
    """One scene's material effects on a HouseSim (sim2-world). `solid_mat`: solid name -> material; `floors`: the
    floor regions over `base_floor`; `params`: sample_params(...)."""

    def __init__(self, sim, solid_mat: Dict[str, str], params: Dict[str, Dict[str, float]], base_floor: str = "wood",
                 floors: Sequence[FloorRegion] = (), seed: int = 0):
        self.params, self.base_floor, self.floors = params, base_floor, list(floors)
        self.rng = np.random.default_rng([seed, 4242])
        mj = sim.mj
        self.geom_mat = np.full(sim.m.ngeom + 1, -1, np.int16)  # (+1: index -1 = no hit)
        self.floor_gid = mj.mj_name2id(sim.m, mj.mjtObj.mjOBJ_GEOM, "floor")
        self.solid_by_gid: Dict[int, object] = {}
        for s in sim.house.solids:
            gid = mj.mj_name2id(sim.m, mj.mjtObj.mjOBJ_GEOM, s.name)
            if gid < 0:
                continue
            mat = solid_mat.get(s.name, "matte")
            self.geom_mat[gid] = MAT_ID.get(mat, 0)
            self.solid_by_gid[gid] = s
            if mat == "glass":
                sim.m.geom_group[gid] = GLASS_GROUP
        self.glass_solids = [s for s in sim.house.solids if solid_mat.get(s.name) == "glass"]
        self.mat_solids = [(s, MAT_ID[solid_mat[s.name]]) for s in sim.house.solids
                           if solid_mat.get(s.name, "matte") not in ("matte", "wood", "carpet")]
        self.stats = {"rays": 0, "drop": 0, "pass": 0, "ghost": 0}

    # --- LiDAR ------------------------------------------------------------------------------------------------------
    def _materials(self, sim, origin, dirs, geomid, dist) -> np.ndarray:
        mats = self.geom_mat[geomid].astype(np.int16)
        fl = (geomid == self.floor_gid) & (dist > 0)
        if fl.any():
            p = origin + dirs[fl] * dist[fl, None]
            mats[fl] = floor_material(self.floors, self.base_floor, p[:, 0], p[:, 1])
        return mats

    def _normals(self, sim, origin, dirs, geomid, dist, idx) -> np.ndarray:
        """World normals at the hits `idx` (box geoms; the floor: +z)."""
        out = np.zeros((len(idx), 3))
        out[:, 2] = 1.0
        p = origin + dirs[idx] * dist[idx, None]
        for g in np.unique(geomid[idx]):
            if g == self.floor_gid or g < 0:
                continue
            m = geomid[idx] == g
            R = sim.d.geom_xmat[g].reshape(3, 3)
            loc = (p[m] - sim.d.geom_xpos[g]) @ R
            out[m] = box_normal(loc, sim.m.geom_size[g]) @ R.T
        return out

    def lidar(self, sim, hits: Dict) -> Dict:
        """The sweep's hits {origin, dirs (world, unit), dist (m; < 0 or 0 = none), geomid} with the material effects
        applied (dist set to -1 for a dropped ray). Called under sim.lock."""
        origin, dirs, dist, geomid = hits["origin"], hits["dirs"].reshape(-1, 3), hits["dist"], hits["geomid"]
        hit = (geomid >= 0) & (dist > 0)
        mats = np.where(hit, self._materials(sim, origin, dirs, geomid, dist), -1)
        special = np.nonzero(hit & (mats >= 0) & np.isin(mats, [MAT_ID[m] for m, p in self.params.items() if p]))[0]
        if not len(special):
            return hits
        n = self._normals(sim, origin, dirs, geomid, dist, special)
        cos_inc = np.abs(np.sum(dirs[special] * n, axis=1))
        oc = lidar_outcome(mats[special], dist[special], cos_inc, self.params, self.rng)
        dist = dist.copy()
        self.stats["rays"] += len(special)
        drop = special[oc == 1]
        dist[drop] = -1.0
        self.stats["drop"] += len(drop)
        thru = special[oc == 2]
        if len(thru):
            self.stats["pass"] += len(thru)
            dist[thru] = self._cast(sim, origin, dirs[thru], exclude_glass=True)
        gh = np.nonzero(oc == 3)[0]
        if len(gh):
            if len(gh) > MAX_GHOST_RAYS:
                dist[special[gh[MAX_GHOST_RAYS:]]] = -1.0
                gh = gh[:MAX_GHOST_RAYS]
            self.stats["ghost"] += len(gh)
            ii = special[gh]
            p = origin + dirs[ii] * dist[ii, None]
            rd = reflect(dirs[ii], n[gh])
            for k, i in enumerate(ii):
                d2 = self._ray(sim, p[k] + rd[k] * 1e-3, rd[k], int(geomid[i]))
                dist[i] = dist[i] + d2 if d2 > 0 else -1.0  # (the phantom along the original direction)
        return dict(hits, dist=dist)

    def _cast(self, sim, origin, dirs, exclude_glass: bool) -> np.ndarray:
        n = len(dirs)
        gid = np.zeros(n, np.int32)
        d = np.zeros(n, np.float64)
        group = np.ones(6, np.uint8)
        if exclude_glass:
            group[GLASS_GROUP] = 0
        sim.mj.mj_multiRay(sim.m, sim.d, np.asarray(origin, float), np.ascontiguousarray(dirs).ravel().copy(), group, 1,
                           -1, gid, d, None, n, 30.0)
        return np.where(gid >= 0, d, -1.0)

    def _ray(self, sim, p, v, skip_gid: int) -> float:
        gid = np.zeros(1, np.int32)
        d = sim.mj.mj_ray(sim.m, sim.d, np.asarray(p, float), np.asarray(v, float), None, 1, -1, gid)
        return float(d) if gid[0] >= 0 and gid[0] != skip_gid else -1.0

    # --- head depth -------------------------------------------------------------------------------------------------
    def point_materials(self, pts_w: np.ndarray, cam_w: np.ndarray) -> np.ndarray:
        """Material id of each world depth point: the floor's (z < 2 cm) or the solid it lies on (within 2 cm), and
        glass in front of it (the ray from the camera crosses a glass solid: glass wins)."""
        mats = np.full(len(pts_w), -1, np.int16)
        fl = pts_w[:, 2] < 0.02
        if fl.any():
            mats[fl] = floor_material(self.floors, self.base_floor, pts_w[fl, 0], pts_w[fl, 1])
        for s, mid in self.mat_solids:
            if mid == MAT_ID["glass"]:
                continue
            c, sn = math.cos(s.yaw), math.sin(s.yaw)
            dx, dy = pts_w[:, 0] - s.x, pts_w[:, 1] - s.y
            lx, ly = c * dx + sn * dy, -sn * dx + c * dy
            on = (np.abs(lx) <= s.hx + 0.02) & (np.abs(ly) <= s.hy + 0.02) & (pts_w[:, 2] >= s.z0 - 0.02) & (
                pts_w[:, 2] <= s.z1 + 0.02) & ~fl
            mats[on] = mid
        for s in self.glass_solids:
            mats[segment_hits_box(cam_w, pts_w, s)] = MAT_ID["glass"]
        return mats

    def depth(self, pts_w: np.ndarray, cam_w: np.ndarray, base_sigma: Optional[np.ndarray] = None) -> np.ndarray:
        """World depth points with the material effects (holes dropped, glass / mirror pushed back along the view ray,
        glossy errors, sunlit extra noise)."""
        if not len(pts_w):
            return pts_w
        mats = self.point_materials(pts_w, cam_w)
        keep, scale, sig = depth_effect(mats, self.rng, self.params)
        v = pts_w - cam_w
        r = np.linalg.norm(v, axis=1)
        extra = np.where(sig > 1.0, self.rng.normal(0.0, 1.0, len(r)) * 0.002 * r ** 2.3 * np.sqrt(np.maximum(
            sig ** 2 - 1.0, 0.0)), 0.0)
        k = scale + extra / np.maximum(r, 1e-6)
        out = cam_w + v * k[:, None]
        return out[keep]


def segment_hits_box(a: np.ndarray, pts: np.ndarray, s) -> np.ndarray:
    """Does the segment from a (3,) to each of pts (N, 3) cross the (yawed) box s, before its end? (slab test)."""
    c, sn = math.cos(s.yaw), math.sin(s.yaw)

    def loc(p):
        dx, dy = p[..., 0] - s.x, p[..., 1] - s.y
        return np.stack([c * dx + sn * dy, -sn * dx + c * dy, p[..., 2] - (s.z0 + s.z1) / 2], axis=-1)
    a_l = loc(np.asarray(a, float)[None, :])[0]
    d = loc(pts) - a_l
    half = np.array([s.hx, s.hy, (s.z1 - s.z0) / 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - a_l) / d
        t2 = (half - a_l) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmin < 0.97)


__all__ = ["FLOORS", "FloorRegion", "MAT_ID", "MATERIALS", "MaterialFx", "Param", "SOURCES", "TABLE", "depth_effect",
           "floor_kind_at", "floor_material", "lidar_outcome", "sample_floor", "sample_params", "segment_hits_box",
           "table_rows"]
