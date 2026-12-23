"""Whole-body contact for the nav sim bench's truth monitor (sim2-realism, 12-22): the robot's body above the chassis
-- torso, head, arms in the carry pose, grippers -- against every solid in 3-D, not only the base's footprint on the floor.

    body = BodyShell("hips_crouch")                 # the official model's surface voxels (sim_sensors.body_voxels)
    hit = body.check(pose, solids)                  # -> BodyHit(clear, part, what) : clear <= 0 is a contact

Why: the footprint check (simbench_world.fp_clear) is 2-D -- a table top 0.76 m up over the footprint counted as
touching even with the base under it and nothing else near, and an arm swinging past a shelf's edge, a gripper under a
table's lip, a head under a low shelf counted as nothing. Here each body voxel (3 cm, its outer shell, z over the floor)
is checked against each solid's 3-D box (yaw, z0..z1) within reach; a voxel centre within CONTACT_TOL of a box is a
contact, reported with the body part (torso / head / arm_l / arm_r / hand_l / hand_r) and the solid. The chassis stays
the footprint's (floor to sim_sensors.BASE_TOP), as before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from roplay.runtime.navigation.house_twin import Solid

CONTACT_TOL = 0.015  # m: half a voxel (a voxel centre this near a surface has the body's surface on it)
REACH = 0.9  # m from base_link in the floor plane beyond which a solid can't meet the body (the arms reach ~0.45 m)


@dataclass
class BodyHit:
    clear: float  # m, the least distance from the body's shell to the solids (<= 0: contact)
    part: str = ""
    what: str = ""  # the solid's name


class BodyShell:
    """The body above the chassis as its outer-shell voxel centres in base_link (z over the floor), with parts."""

    def __init__(self, posture: str = "hips_crouch"):
        from roplay.runtime.navigation import sim_sensors as ss

        xyz, part, names, vox = ss.body_voxels(posture)
        ijk = np.round(xyz / vox - 0.5).astype(int)
        cells = {tuple(c) for c in ijk}
        nb = np.zeros(len(ijk), int)
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nb += np.array([(c[0] + d[0], c[1] + d[1], c[2] + d[2]) in cells for c in ijk])
        keep = (nb < 6) & (xyz[:, 2] > ss.BASE_TOP)
        self.xyz, self.part, self.names, self.vox = xyz[keep], part[keep], names, vox
        self.tol = CONTACT_TOL

    def world(self, pose) -> np.ndarray:
        c, s = math.cos(pose[2]), math.sin(pose[2])
        x, y = self.xyz[:, 0], self.xyz[:, 1]
        return np.c_[pose[0] + c * x - s * y, pose[1] + s * x + c * y, self.xyz[:, 2]]

    def check(self, pose, solids: Sequence[Solid]) -> BodyHit:
        """The body's least clearance to `solids` at base pose `pose` (world), the part and solid nearest."""
        best = BodyHit(math.inf)
        near = [s for s in solids if math.hypot(s.x - pose[0], s.y - pose[1]) - math.hypot(s.hx, s.hy) < REACH]
        if not near:
            return best
        P = self.world(pose)
        for s in near:
            d = box_dist(P, s)
            k = int(np.argmin(d))
            if d[k] - self.tol < best.clear:
                best = BodyHit(float(d[k] - self.tol), self.names[int(self.part[k])], s.name)
        return best


def box_dist(P: np.ndarray, s: Solid) -> np.ndarray:
    """Distance from points (n, 3) to a solid's 3-D box (0 inside)."""
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    dx, dy = P[:, 0] - s.x, P[:, 1] - s.y
    lx, ly = c * dx + sn * dy, -sn * dx + c * dy
    ex = np.maximum(np.abs(lx) - s.hx, 0.0)
    ey = np.maximum(np.abs(ly) - s.hy, 0.0)
    ez = np.maximum(np.maximum(s.z0 - P[:, 2], P[:, 2] - s.z1), 0.0)
    return np.sqrt(ex * ex + ey * ey + ez * ez)


class BodyContacts:
    """Contact events of the body (rising edges per part), for the monitor: `sample(pose, solids)` each truth step."""

    def __init__(self, posture: str = "hips_crouch"):
        self.shell = BodyShell(posture)
        self.reset()

    def reset(self) -> None:
        self.events = 0
        self.parts: List[str] = []
        self.min_clear = math.inf
        self._in: Optional[str] = None

    def sample(self, pose, solids: Sequence[Solid], t: float = 0.0) -> BodyHit:
        hit = self.shell.check(pose, solids)
        self.min_clear = min(self.min_clear, hit.clear)
        touching = hit.clear <= 1e-6  # (a voxel centre exactly CONTACT_TOL off a face: touching)
        if touching and self._in is None:
            self.events += 1
            self.parts.append(f"{hit.part}~{hit.what} t={t:.1f} at {pose[0]:.2f},{pose[1]:.2f}")
        self._in = hit.part if touching else None
        return hit


def solids_for_body(solids: Sequence[Solid]) -> List[Solid]:
    """The solids the body above the chassis could meet: anything reaching above the chassis top."""
    from roplay.runtime.navigation.sim_sensors import BASE_TOP

    return [s for s in solids if s.z1 > BASE_TOP]


__all__ = ["BodyContacts", "BodyHit", "BodyShell", "box_dist", "solids_for_body"]
