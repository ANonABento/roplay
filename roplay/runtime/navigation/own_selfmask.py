"""The robot's own body as a self-mask for our 3-D map (sim2-ownnav2, 12-22), behind ROPLAY_NAV_OWN=1.

sim2-ownnav dropped LiDAR / depth points in widened boxes round base_link (0.44 x 0.38 m below 0.6 m, 0.44 x 0.40
above) after the realistic LiDAR's hits on the carried arms boxed the start in. The boxes drop everything within ~4-7 cm
of the chassis at every height: a table top's edge over the bumper, a shelf edge beside the shoulder.

Here the mask is the body itself: the official G2 model's FK voxels in the drive posture (sim_sensors.body_voxels:
configs/robots/agibot_g2_omnipicker_body_vox.npz, 3 cm, "hips_crouch" -- today's drive -- or "chest_upright" with
ROPLAY_DRIVE_POSTURE=1), dilated by PAD (the LiDAR's 2 cm sigma x ~2.5 + the voxel's half), plus the chassis (the
footprint + CHASSIS_PAD up to CHASSIS_TOP: the mixed edge returns the realistic LiDAR gives at the chassis' sides,
|y| 0.34-0.38, sim2-ownnav). A point inside either is the robot. Fixed postures only: the arms in another pose (a
gesture while driving) are not in it -- the driver keeps the carry pose while it drives (drive_posture).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import ndimage

PAD = 0.06  # m round each body voxel (2 voxels of 3 cm)
CHASSIS = (0.40, 0.39, 0.33)  # m front / back / side of base_link (watch.FOOTPRINT)
CHASSIS_PAD = 0.05  # m (the side mixed returns at |y| 0.34-0.38)
CHASSIS_TOP = 0.30  # m over the floor: the chassis cover (0.21, sim_sensors.BASE_TOP) + the LiDAR housings / bumper
EXTENT = ((-0.60, 0.60), (-0.60, 0.60), (0.0, 2.0))  # m: the mask's box in base_link (x, y) and over the floor (z)


def posture_now(env=None) -> str:
    """The body_voxels posture the driver drives in: chest_upright with ROPLAY_DRIVE_POSTURE=1, else hips_crouch."""
    from roplay.runtime.navigation import drive_posture

    return "chest_upright" if drive_posture.enabled(env) else "hips_crouch"


class SelfMask:
    """`inside(p)` (N, 3) base_link x, y and z over the floor -> bool (N,): the robot's own body or chassis."""

    def __init__(self, posture: Optional[str] = None, pad: float = PAD):
        from roplay.runtime.navigation.sim_sensors import body_voxels

        self.posture = posture or posture_now()
        xyz, _part, _names, vox = body_voxels(self.posture)
        self.res = vox
        lo = np.array([e[0] for e in EXTENT])
        hi = np.array([e[1] for e in EXTENT])
        n = np.ceil((hi - lo) / vox).astype(int)
        g = np.zeros(tuple(n), bool)
        ijk = np.floor((xyz - lo) / vox).astype(int)
        ok = np.all((ijk >= 0) & (ijk < n), axis=1)
        g[tuple(ijk[ok].T)] = True
        it = max(1, int(math.ceil(pad / vox)))
        self.grid = ndimage.binary_dilation(g, ndimage.generate_binary_structure(3, 1), iterations=it)
        self.lo = lo

    def inside(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float).reshape(-1, 3)
        f, b, sd = (v + CHASSIS_PAD for v in CHASSIS)
        chassis = (p[:, 0] < f) & (p[:, 0] > -b) & (np.abs(p[:, 1]) < sd) & (p[:, 2] < CHASSIS_TOP)
        ijk = np.floor((p - self.lo) / self.res).astype(np.int64)
        n = np.array(self.grid.shape)
        ok = np.all((ijk >= 0) & (ijk < n), axis=1)
        body = np.zeros(len(p), bool)
        body[ok] = self.grid[tuple(ijk[ok].T)]
        return chassis | body


__all__ = ["SelfMask", "posture_now"]
