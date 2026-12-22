"""Sensor models shared by the nav twins (sim2-realism, 12-22): the head depth camera's noise as measured on the robot,
and the Mid-360 LiDAR's effects beyond plain range noise. One implementation for floor_card (the floor watch's card)
and the nav sim bench (house_twin / simbench_world).

Every number says where it came from: MEASURED (on our robot), PUBLISHED (a datasheet or paper) or GUESS.

**Head depth** (Orbbec Gemini 335Lg, active stereo; `depth_noise`): MEASURED 12-17 on
data/robot/pp_1215/20261216_151856_watchrec_empty (40 still frames): temporal sd 0.9 / 2.0 / 4.0 / 11 / 17 / 25 / 62 mm
at 0.6 / 1.0 / 1.5 / 2.0 / 2.5 / 3.0 / 4.0 m (~2 mm * z^2.3), neighbour correlation 0.57 at 1 px, 0.24 at 4 px; holes
14 % of the image (15 % flicker); the floor's time-averaged residual to a plane -9 mm at 0.8 m .. +10 mm at 2.5 m (a
depth-scale bowl). Fitted on the floor watch's strided grid (FLOOR_STRIDE 4 px): applied to a full-resolution image the
correlation is a little short (the robot's is 0.57 at 1 px).

**Mid-360 LiDAR** (`LidarModel`, applied by house_twin.HouseSim.lidar when the sim has one):
- range sigma 2 cm (PUBLISHED: Livox Mid-360 spec, <= 2 cm 1 sigma at 10 m; the profile's range_sigma_m), grown at a
  grazing incidence: sigma / max(cos, COS_FLOOR) ** INC_EXP (GUESS: a beam footprint stretched over the surface; Livox
  publish no incidence curve);
- returns lost at a grazing incidence (cos < GRAZE_COS: GRAZE_DROP, GUESS) and at random (DROPOUT, GUESS: the
  published false-alarm ratio is < 0.01 %, nothing on misses; indoor matte walls return almost every shot);
- mixed ("edge") points: a beam that straddles a depth edge returns a range between the near and the far surface
  (MIXED_P of the near rays at an edge of more than MIXED_JUMP, GUESS: the same effect as the depth camera's flying
  pixels, FLYING_P; the Mid-360's beam divergence is not published in its spec sheet);
- the robot's own body (`body_voxels`, from the official G2 model's FK in its drive posture): a ray that meets the
  torso, the head, an arm or a gripper first is blocked -- nothing behind it is seen; SELF_RETURN of them return the
  body's point (the rest no return)
  (on the robot 11-28, data/robot/g2_2026-11-28/lidar_self_analysis.json: 5.9 % / 7.1 % of the front / rear points
  were the robot itself, 69 % / 93 % of them inside perception.lidar.SELF_BOX);
- a per-hit material hook, `apply_material(hits, material_ids)`, identity here (the materials table is sim2-world's).

The material hook's interface (stable: sim2-world plugs into it):

    def apply_material(hits: LidarHits, material_ids: np.ndarray) -> LidarHits

`hits` is one sweep of one sensor before noise (every ray, not only the ones that returned); `material_ids` the
material of each ray's hit (int, len n; `HouseSim.geom_material[hits.geom]`, 0 = default; -1 where the ray hit nothing
or the robot itself). It returns the hits to use (the same object, changed, or a new one): it may lower `keep` (a
return lost: black, glass at a glancing angle), change `dist` / `geom` / `normal` (a pass-through re-cast with
`hits.recast`, a mirror's virtual point), or set `extra_sigma` (m, per ray, added in quadrature to the range noise).
It must not change `n`. Incidence noise, edge points, random dropout and the range limits are applied after it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --- head depth (MEASURED 12-17; was floor_card's: floor_card re-exports these names) -----------------------------------
NOISE_SD = (0.002, 2.3)  # m at 1 m, exponent
NOISE_CORR = 0.25  # share of the noise correlated over neighbouring strided pixels (4 px apart: 0.24)
NOISE_OUTLIER = 0.005  # share of pixels with a 5 %-of-range error
NOISE_HOLES = 0.10  # random dropout
NOISE_BOWL = 0.010  # depth * (1 + bowl * rho^2), rho^2 the normalized image radius^2 (~ +1-2 cm at the far floor)
NOISE_RANGE = 5.0  # m: no reading past this
FLYING_P = 0.4  # chance a strided pixel at a depth edge reads between the near and the far surface
LAG_S = 0.14  # s: the joints read with a head depth frame are this much newer than its exposure (12-17 recordings:
#               the floor's tilt vs the head's pitch rate, -0.95 correlation; best fit 0.14 s on two runs)
FLYING_JUMP = 0.10  # m: a neighbour this much further makes a pixel an edge pixel


def depth_noise(z: np.ndarray, rho2: np.ndarray, rng: np.random.Generator, *, sd: Tuple[float, float] = NOISE_SD,
                corr: float = NOISE_CORR, outlier: float = NOISE_OUTLIER, holes: float = NOISE_HOLES,
                bowl: float = NOISE_BOWL, flying: float = FLYING_P, scale: float = 1.0
                ) -> Tuple[np.ndarray, np.ndarray]:
    """The measured head depth noise on a true depth image `z` (m, HxW, inf / nan where nothing was hit): the depth-scale
    bowl, range-dependent noise (sd[0] * z^sd[1], times `scale`) partly correlated between neighbours, outliers,
    flying pixels at depth edges. `rho2`: each pixel's normalized image radius^2 ((u-cx)/fx)^2 + ((v-cy)/fy)^2.
    Returns (noisy depth: inf where nothing, the random holes mask): the caller applies the holes (after any
    scene-specific dark / glossy patches, as floor_card does). The random draws are in floor_card's original order."""
    from scipy import ndimage

    h, w = z.shape
    z = z * (1.0 + bowl * rho2)
    zf = np.where(np.isfinite(z), z, 50.0)
    sdv = sd[0] * np.power(np.minimum(zf, 10.0), sd[1]) * scale
    c = ndimage.gaussian_filter(rng.standard_normal((h, w)), 0.8)
    c /= max(float(c.std()), 1e-9)
    e = sdv * (math.sqrt(1 - corr ** 2) * rng.standard_normal((h, w)) + corr * c)
    out = rng.random((h, w)) < outlier
    e[out] += rng.standard_normal(int(out.sum())) * 0.05 * zf[out]
    nb_max = np.maximum.reduce([np.roll(zf, 1, 0), np.roll(zf, -1, 0), np.roll(zf, 1, 1), np.roll(zf, -1, 1)])
    edge = (nb_max - zf > FLYING_JUMP) & (rng.random((h, w)) < flying)
    zf = zf.copy()
    zf[edge] += rng.random(int(edge.sum())) * np.minimum(nb_max[edge] - zf[edge], 3.0)
    z = np.where(np.isfinite(z), zf + e, np.inf)
    hole = rng.random((h, w)) < holes
    return z, hole


def rho2_grid(h: int, w: int, f: float, cx: float, cy: float, stride: int = 1) -> np.ndarray:
    """((u-cx)/f)^2 + ((v-cy)/f)^2 on the strided pixel grid (a pinhole without distortion: the bench's camera)."""
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    return ((u - cx) / f) ** 2 + ((v - cy) / f) ** 2


def measured_depth(depth: np.ndarray, rng: np.random.Generator, f: float, cx: float, cy: float, stride: int = 1,
                   scale: float = 1.0, max_range: float = NOISE_RANGE) -> np.ndarray:
    """A rendered planar depth image (m; 0 / far plane where nothing) with the measured noise, holes and range limit:
    0 where there is no reading (as the robot's depth). `stride`: the image is already the strided grid."""
    h, w = depth.shape
    z = np.where(depth > 0, depth.astype(np.float64), np.inf)
    zn, hole = depth_noise(z, rho2_grid(h * stride, w * stride, f, cx, cy, stride)[:h, :w], rng, scale=scale)
    ok = np.isfinite(zn) & ~hole & (zn > 0.1) & (zn < max_range)
    return np.where(ok, zn, 0.0).astype(np.float32)


# --- the Mid-360 LiDAR -------------------------------------------------------------------------------------------------
DROPOUT = 0.02  # GUESS: share of returns lost at random (indoor, matte, < 5 m)
COS_FLOOR = 0.1  # the incidence factor's floor (cos 84 deg)
INC_EXP = 0.5  # GUESS: sigma grows as cos^-INC_EXP (x 1.4 at 60 deg, x 2.2 at 78 deg)
GRAZE_COS = 0.17  # GUESS: under this cos (beyond ~80 deg) a return is often lost
GRAZE_DROP = 0.5  # GUESS
MIXED_P = 0.3  # GUESS: share of the near rays at a depth edge that return a mixed point
MIXED_JUMP = 0.10  # m: the range jump between neighbouring rays that makes an edge
HOUSING_R = 0.12  # m round a sensor where body voxels are left out. GUESS-fit: the model's hips carry puts the left
#                   gripper 2-10 cm over the front-left Mid-360 (inside its 65 x 65 x 60 mm housing, PUBLISHED); left in,
#                   it blocked 78 % of that sensor's rays, while the robot's raw sweeps (data/robot/snap_1130, MEASURED)
#                   have 31 % front / 19 % rear no-returns and 3-4 % of points within 0.36 m. At 0.12: 44 % / 30 % blocked
SELF_RETURN = 0.15  # GUESS-fit: share of rays on the body that return a point (the rest none): the 11-30 raw rear sweep
#                     has 4 % of its points within 0.36 m where the model puts 21 % of the rays on the body
SELF_GEOM = -2  # LidarHits.geom of a ray that hit the robot's own body
NO_GEOM = -1


@dataclass
class LidarHits:
    """One sweep of one sensor, every ray (module doc: the material hook's input). World frame unless said."""
    origin: np.ndarray  # (3,) the sensor
    dirs: np.ndarray  # (n, 3) unit ray directions, world
    dist: np.ndarray  # (n,) m along the ray; inf: no return
    geom: np.ndarray  # (n,) int: the MuJoCo geom hit; NO_GEOM nothing, SELF_GEOM the robot's own body
    normal: np.ndarray  # (n, 3) unit surface normal at the hit, facing the sensor (zeros: none)
    keep: np.ndarray  # (n,) bool: the ray returns a point
    extra_sigma: np.ndarray  # (n,) m, added in quadrature to the range noise (a material's own)
    recast: Optional[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None
    # recast(origins (k, 3), dirs (k, 3)) -> (dist (k,), geom (k,)): cast again from inside the scene (a pass-through)

    @property
    def n(self) -> int:
        return len(self.dist)

    @property
    def cos_inc(self) -> np.ndarray:
        """|cos| of each hit's incidence angle (1: head on; 0: grazing or no hit)."""
        return np.abs(np.einsum("ij,ij->i", self.dirs, self.normal))


def apply_material(hits: LidarHits, material_ids: np.ndarray) -> LidarHits:
    """The default material: nothing changes (module doc: sim2-world's table replaces this)."""
    return hits


@dataclass
class LidarModel:
    """The LiDAR effects beyond range noise (module doc), each switchable for an A/B. `scale` multiplies every
    rate (dropout, grazing loss, mixed points) for a robustness sweep; `sigma_scale` the range noise."""
    dropout: float = DROPOUT
    inc_exp: float = INC_EXP
    graze_cos: float = GRAZE_COS
    graze_drop: float = GRAZE_DROP
    mixed_p: float = MIXED_P
    mixed_jump: float = MIXED_JUMP
    self_occlusion: bool = True
    posture: str = "hips_crouch"  # body_voxels' posture
    self_return: float = SELF_RETURN  # chance a ray that meets the body returns that point (else nothing)
    scale: float = 1.0
    sigma_scale: float = 1.0


def edge_mixed(dist: np.ndarray, shape: Tuple[int, int], rng: np.random.Generator, p: float, jump: float
               ) -> np.ndarray:
    """Ranges with mixed points: on the ray grid `shape` (azimuth x elevation, `dist` raveled in that order), the near
    ray of a neighbouring pair (along azimuth) more than `jump` apart reads, with chance p, a range uniformly between
    the two surfaces (a beam straddling the edge)."""
    if p <= 0 or dist.size != shape[0] * shape[1]:
        return dist
    g = np.where(np.isfinite(dist), dist, 1e9).reshape(shape)  # (no return: "very far", never the near side)
    nb = np.roll(g, -1, axis=0)  # (azimuth wraps round: 360 deg)
    both = (g < 1e8) & (nb < 1e8)
    near = both & (nb - g > jump) & (rng.random(shape) < p)
    out = g.copy()
    out[near] = g[near] + rng.random(int(near.sum())) * (nb[near] - g[near])
    nb2 = np.roll(g, 1, axis=0)
    both2 = (g < 1e8) & (nb2 < 1e8) & ~near
    near2 = both2 & (nb2 - g > jump) & (rng.random(shape) < p)
    out[near2] = g[near2] + rng.random(int(near2.sum())) * (nb2[near2] - g[near2])
    return np.where(out < 1e8, out, np.inf).ravel()


def lidar_effects(hits: LidarHits, model: LidarModel, sigma: float, rng: np.random.Generator,
                  grid: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """After the material hook: the noisy range of every ray (inf: no return): incidence noise and grazing loss,
    mixed edge points (`grid`: the rays' azimuth x elevation shape), random dropout. `sigma`: the range sigma (m)."""
    n = hits.n
    dist = hits.dist.copy()
    keep = hits.keep & np.isfinite(dist)
    cos = np.where(hits.geom == SELF_GEOM, 1.0, hits.cos_inc)
    has_n = np.any(hits.normal != 0.0, axis=1)
    cos = np.where(has_n, cos, 1.0)  # (no normal known: head on)
    k = model.scale
    if model.graze_drop > 0:
        keep &= ~((cos < model.graze_cos) & (rng.random(n) < min(1.0, model.graze_drop * k)))
    if grid is not None and model.mixed_p > 0:
        dist = edge_mixed(np.where(keep, dist, np.inf), grid, rng, min(1.0, model.mixed_p * k), model.mixed_jump)
    if model.dropout > 0:
        keep &= rng.random(n) >= min(1.0, model.dropout * k)
    sig = sigma * model.sigma_scale * np.power(np.maximum(cos, COS_FLOOR), -model.inc_exp)
    sig = np.sqrt(sig ** 2 + hits.extra_sigma ** 2)
    noisy = dist + rng.normal(0.0, 1.0, n) * sig
    return np.where(keep, noisy, np.inf)


# --- the robot's own body (the official G2 model's FK) --------------------------------------------------------------------
# 3 cm voxels of the G2 above the chassis in base_link, each with its part (torso, head, arm_l / arm_r, hand_l / hand_r):
# the official model's mesh surfaces (data/twin/g2, AgibotTech genie_sim_robot_model) by FK, MEASURED in the sense of
# the maker's own geometry (scripts/nav_body_boxes.py regenerates BODY_VOX). Posture "hips_crouch": the body joints of
# the 11-30 crouch snapshot (drive_posture.CROUCH_SNAPSHOT) with the "hips" carry -- how the robot drives today;
# "chest_upright": the torso upright with the "chest" carry (ROPLAY_DRIVE_POSTURE=1). The chassis is not in it: the
# footprint (fake_vendor.FOOTPRINT, floor to BASE_TOP) is the base's truth everywhere else.
BODY_VOX = Path(__file__).resolve().parents[3] / "configs" / "robots" / "agibot_g2_omnipicker_body_vox.npz"
BASE_LINK_Z = 0.0408  # m, base_link over the floor in the official model (house_twin.HEAD_CAM_Z's note)
BASE_TOP = 0.21  # m over the floor: the chassis cover's top (FK: 0.168 m over base_link)
SELF_RES = math.radians(0.25)  # rad: the self-occlusion table's cell (azimuth and elevation, sensor frame)
_BODY: Dict[str, Tuple[np.ndarray, np.ndarray, List[str], float]] = {}
_SELF: Dict[Tuple, Tuple[np.ndarray, float]] = {}


def body_voxels(posture: str = "hips_crouch") -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    """(centres (n, 3) in base_link with z over the FLOOR, part index per voxel, part names, voxel size)."""
    if posture not in _BODY:
        z = np.load(BODY_VOX)
        xyz = z[f"{posture}_xyz"].astype(np.float64) + [0.0, 0.0, BASE_LINK_Z]
        _BODY[posture] = (xyz, z[f"{posture}_part"].astype(np.int32), [str(x) for x in z["parts"]], float(z["vox"]))
    return _BODY[posture]


def self_table(t: Sequence[float], R: np.ndarray, posture: str = "hips_crouch") -> Tuple[np.ndarray, float]:
    """The body's range from a sensor at base_link `t` with rotation `R` (sensor -> base), per direction cell (azimuth
    -pi..pi x elevation -pi/2..pi/2 in SELF_RES, sensor frame): inf where the body isn't. Each voxel splatted over its
    angular size (a z-buffer); voxels within HOUSING_R of the sensor are left out (its own housing: the model's pose
    puts a part there, the real one can't be); cached per sensor."""
    key = (tuple(round(float(v), 4) for v in t), tuple(np.round(R, 4).ravel()), posture)
    if key in _SELF:
        return _SELF[key]
    xyz, _p, _n, vox = body_voxels(posture)
    q = (xyz - [0.0, 0.0, BASE_LINK_Z] - np.asarray(t, float)) @ R  # sensor frame
    r = np.linalg.norm(q, axis=1)
    q, r = q[r > HOUSING_R], r[r > HOUSING_R]
    az = np.arctan2(q[:, 1], q[:, 0])
    el = np.arcsin(np.clip(q[:, 2] / np.maximum(r, 1e-9), -1, 1))
    n_az, n_el = int(round(2 * math.pi / SELF_RES)), int(round(math.pi / SELF_RES)) + 1
    tab = np.full((n_az, n_el), np.inf)
    half = np.arctan(0.5 * math.sqrt(3) * vox / np.maximum(r, 1e-3))
    for k in np.argsort(-r):  # far first, near overwrites (a min z-buffer either way)
        de = half[k]
        da = de / max(math.cos(el[k]), 0.05)
        e0, e1 = int((el[k] - de + math.pi / 2) / SELF_RES), int((el[k] + de + math.pi / 2) / SELF_RES) + 1
        a0, a1 = int(math.floor((az[k] - da + math.pi) / SELF_RES)), int(math.floor((az[k] + da + math.pi) / SELF_RES)) + 1
        rows = np.arange(a0, a1) % n_az
        sub = tab[rows, max(e0, 0):min(e1, n_el)]
        tab[rows, max(e0, 0):min(e1, n_el)] = np.minimum(sub, r[k] - vox / 2)
    _SELF[key] = (tab, SELF_RES)
    return _SELF[key]


def self_range(dirs_sensor: np.ndarray, table: Tuple[np.ndarray, float]) -> np.ndarray:
    """The body's range along each sensor-frame unit ray (inf: the ray misses the body)."""
    tab, res = table
    az = np.arctan2(dirs_sensor[:, 1], dirs_sensor[:, 0])
    el = np.arcsin(np.clip(dirs_sensor[:, 2], -1, 1))
    i = np.floor((az + math.pi) / res).astype(int) % tab.shape[0]
    j = np.clip(np.floor((el + math.pi / 2) / res).astype(int), 0, tab.shape[1] - 1)
    return tab[i, j]


__all__ = ["FLYING_P", "LAG_S", "LidarHits", "LidarModel", "NOISE_BOWL", "NOISE_CORR", "NOISE_HOLES",
           "NOISE_OUTLIER", "NOISE_RANGE", "NOISE_SD", "apply_material", "body_voxels", "depth_noise", "edge_mixed",
           "lidar_effects", "measured_depth", "rho2_grid", "self_range", "self_table"]
