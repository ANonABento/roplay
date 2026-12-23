"""Articulated items in the twin: a clamshell box (base + lid on a hinge), for demo 2's burger box.

An asset in `configs/items/<name>/item.yaml` with `articulated: clamshell` is built here instead of
from convex parts (an Item with `shape: "mesh"`, `mesh: <name>`, routed by mesh_items.add_mesh_item).
`dims` are the closed box's bounding box (full x, y, z), so placement and perception keep treating it
as a box of those extents. Frame: origin at the closed box's centre, z up; the hinge runs along the
back edge (+x, away from a robot facing the item's -x side) at the top of the base; the lid opens upward
about +y (0 = closed, up to `open_max_deg`; 180 = lying open on the table when lid and base are equal).
The lid is a child body `<item>_lid` with hinge joint `<item>_hinge`; parent-child contacts are off, so
a closed lid rests on its joint limit, and a lid opened past upright rests open on the far limit.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np


def add_clamshell(spec, body, it, info: Dict, item_geom, mujoco) -> None:
    X, Y, Z = (float(v) for v in it.dims)
    hb = Z * float(info.get("base_frac", 0.55))          # base height
    hl = Z - hb                                          # lid height
    t = float(info.get("wall_m", 0.003))
    lid_share = float(info.get("lid_mass_frac", 0.4))
    box = mujoco.mjtGeom.mjGEOM_BOX
    z0 = -Z / 2

    def shell(b, prefix, x0, z_floor, h, floor_at_top, mass):
        """An open box: a plate (bottom of the base or top of the lid) and four walls, as box geoms."""
        zp = z_floor + h - t / 2 if floor_at_top else z_floor + t / 2
        parts = [([x0 + X / 2, 0, zp], [X / 2, Y / 2, t / 2])]
        zc = z_floor + h / 2
        parts += [([x0 + X / 2 + sx * (X / 2 - t / 2), 0, zc], [t / 2, Y / 2, h / 2]) for sx in (-1, 1)]
        parts += [([x0 + X / 2, sy * (Y / 2 - t / 2), zc], [X / 2, t / 2, h / 2]) for sy in (-1, 1)]
        areas = np.array([4 * h_[0] * h_[1] + 4 * h_[1] * h_[2] + 4 * h_[0] * h_[2] for _, h_ in parts])
        for k, (pos, half) in enumerate(parts):
            item_geom(b, f"{prefix}_geom{k}", box, half, it, float(mass * areas[k] / areas.sum()), pos)

    shell(body, it.name, -X / 2, z0, hb, False, it.mass * (1 - lid_share))
    lid = body.add_body()
    lid.name = f"{it.name}_lid"
    lid.pos = [X / 2, 0, z0 + hb]                       # the hinge line
    j = lid.add_joint()
    j.name, j.type = f"{it.name}_hinge", mujoco.mjtJoint.mjJNT_HINGE
    j.axis = [0, 1, 0]
    j.range = [0, math.radians(float(info.get("open_max_deg", 115)))]
    j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    j.damping = [float(info.get("hinge_damping", 0.002))] * 3
    j.frictionloss = float(info.get("hinge_friction", 0.001))
    shell(lid, f"{it.name}_lid", -X, 0.0, hl, True, it.mass * lid_share)
    site = lid.add_site()
    site.name, site.pos = f"{it.name}_lid_front", [-X, 0, hl]


def lid_angle(m, d, item: str) -> float:
    """The lid's opening angle, rad (0 = closed)."""
    return float(d.qpos[m.jnt_qposadr[m.joint(f"{item}_hinge").id]])


def set_lid(m, d, item: str, angle: float) -> None:
    import mujoco

    d.qpos[m.jnt_qposadr[m.joint(f"{item}_hinge").id]] = angle
    d.qvel[m.jnt_dofadr[m.joint(f"{item}_hinge").id]] = 0.0
    mujoco.mj_forward(m, d)


def is_closed(m, d, item: str, tol_deg: float = 5.0) -> bool:
    return lid_angle(m, d, item) < math.radians(tol_deg)
