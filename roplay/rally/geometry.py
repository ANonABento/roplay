"""Frames and paddle geometry.

table frame (spec section 2): origin at the centre of the playing surface; +x from the robot toward
the human; +y the robot's left; +z up. Net plane x = 0, top at z = 0.1525.

base frame: the robot's base_link. `TableFrame` holds where the table is relative to the robot
(from calibration on the robot; given in the twin).

paddle: blade centre `paddle_out_m` beyond the right tool tcp along the tool's z (approach) axis,
the handle in the fingers. Blade axes: x = tool y (across), y = tool z (toward the blade tip; the
handle is on -y), z = tool x = the hitting face's normal.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from roplay.rally.ballistics import NET_H, TABLE_X, TABLE_Y
from roplay.rally.config import RallyConfig


@dataclass
class TableFrame:
    """p_table = R @ p_base + t."""
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def behind_end(cls, standoff: float = 0.35, y: float = 0.0, base_z: float = -0.719, yaw: float = 0.0):
        """The robot facing +x, its base_link `standoff` behind its end line, `y` to its left of
        the centre line; base_link `base_z` relative to the table top (twin: 41 mm over the floor)."""
        c, s = math.cos(yaw), math.sin(yaw)
        return cls(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.array([-TABLE_X - standoff, y, base_z]))

    def to_table(self, p_base) -> np.ndarray:
        return self.R @ np.asarray(p_base, float) + self.t

    def to_base(self, p_table) -> np.ndarray:
        return self.R.T @ (np.asarray(p_table, float) - self.t)

    def rot_to_table(self, R_base) -> np.ndarray:
        return self.R @ R_base

    def dir_to_base(self, d_table) -> np.ndarray:
        return self.R.T @ np.asarray(d_table, float)


def blade_rotation(R_tool: np.ndarray) -> np.ndarray:
    """Blade axes (columns x, y, z) from the tool frame's rotation."""
    return np.column_stack([R_tool[:, 1], R_tool[:, 2], R_tool[:, 0]])


def paddle_corners(pos: np.ndarray, R_blade: np.ndarray, cfg: RallyConfig) -> np.ndarray:
    """The 16 corners of the blade and handle boxes (same frame as pos / R_blade). Run 6: a tilted / offset mount's
    adapter adds its boxes (roplay.rally.mount.parts); today's mount takes the lines below unchanged."""
    if cfg.paddle_mount_deg[0] or getattr(cfg, "paddle_mount_offset_m", 0.0) or \
            (getattr(cfg, "paddle_grip", "handle") or "handle") != "handle":  # run 7: an in-hand / sleeve grip's parts
        from roplay.rally.mount import corners

        return corners(np.asarray(pos, float), R_blade, cfg)
    bx, by, bz = cfg.paddle_blade_box_m
    hx, hy, hz = cfg.paddle_handle_box_m
    out = []
    for centre, (sx, sy, sz) in (((0.0, 0.0, 0.0), (bx, by, bz)), ((0.0, -(by + hy) / 2, 0.0), (hx, hy, hz))):
        for a, b, c in itertools.product((-0.5, 0.5), repeat=3):
            out.append(pos + R_blade @ (np.array(centre) + np.array([a * sx, b * sy, c * sz])))
    return np.array(out)


def clearances(corners_table: np.ndarray) -> Tuple[float, float]:
    """(table clearance, net clearance) of the paddle's corners in the table frame.
    Table: lowest corner height above the top among corners over the table (+inf if none);
    a corner under the top's height inside the table's footprint counts as negative.
    Net: distance on the robot's side of the net plane of the corner nearest it (negative = past it)."""
    over = (np.abs(corners_table[:, 0]) <= TABLE_X) & (np.abs(corners_table[:, 1]) <= TABLE_Y)
    table = float(corners_table[over, 2].min()) if over.any() else math.inf
    net = float(-corners_table[:, 0].max())
    return table, net


def table_distance(corners_table: np.ndarray, slab: float = 0.025) -> float:
    """How close the paddle's corners come to the table's body (its top slab, `slab` thick): 0 = touching.
    Finite everywhere -- unlike `clearances`' over-table number, which is +inf while the paddle stays
    behind the end line (the zones), however close it is to the edge."""
    lo, hi = np.array([-TABLE_X, -TABLE_Y, -slab]), np.array([TABLE_X, TABLE_Y, 0.0])
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - corners_table, corners_table - hi)), axis=1).min())


def net_top() -> float:
    return NET_H
