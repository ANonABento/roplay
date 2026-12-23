"""The vendor's occupancy map as a static layer for our own planner (sim2-ownnav2, 12-22), behind ROPLAY_NAV_OWN=1.

The vendor keeps localisation, SLAM and the map (sim2-ownnav §1.4); its map is what the base drives in, so our planner
reads it too:
- under the live layers in the planner's 8 m window (costmap.LiveCostmap.static): what the LiDARs can't see now (behind
  the base, round a corner, a wall past a person) is still there;
- for a goal past the window: a coarse route on the map (`route_point`) and the window's goal on it, instead of the
  straight line to the window's edge (costmap.fit), which ended inside walls and boxed the lead-in in
  (sim2-ownnav §3.2, "no way to the place on the map").

Sources:
    from_map_dir(dir)                    # the robot: the map files (grid_map/occupancy_map_color.png + grid_map_info.txt,
                                         # simbench_room1's reader, map frame); $ROPLAY_NAV_OWN_MAP names the dir
    from_house(house, map_origin)        # the bench: the fake vendor's own map (its planner's house: the Rig's plan_house)

The map is 2-D (the vendor's LiDAR at mapping time): it goes into the planner's low band only. Things moved since the
map was made are the live layers' business. A thing the map has that is gone (a moved chair) still blocks: the live
layers don't clear the map (open issue; the bench's maps are fresh by construction, a robot's map may not be).
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.costmap import StaticLayer

MAP_ENV = "ROPLAY_NAV_OWN_MAP"  # the vendor map's dir on the robot (grid_map/ inside it); unset: no static layer
RES = 0.05  # m: the vendor grid's cell (map 4: 20 cells / m)
ROUTE_RES = 0.10  # m: the coarse route's cell
ROUTE_R = 0.30  # m from the map's walls a route's cell keeps (the base's half width 0.33 less a cell: a door of 0.70 m
#                 must stay open in the route; the fine field decides whether the base fits)
ROUTE_AHEAD = 0.6  # m inside the window's edge the window's goal is put on the route


def from_house(house, map_origin: Sequence[float], res: float = RES, pad: float = 1.0) -> StaticLayer:
    """The bench's vendor map: every solid the base can touch (house.footprints(), floor features left out) and all
    beyond the rooms and doorways (house_twin.floor_free's rule: unknown is not floor) rasterised in the MAP frame (map_origin: the map's origin pose in the world, as fake_vendor.World.map_origin)."""
    bx0, bx1, by0, by1 = house.bounds
    ox, oy, oth = (float(v) for v in map_origin)
    c, s = math.cos(oth), math.sin(oth)
    # the house's corners in the map frame -> the map grid's extent
    cx = np.array([bx0, bx1, bx1, bx0]) - ox
    cy = np.array([by0, by0, by1, by1]) - oy
    mx, my = c * cx + s * cy, -s * cx + c * cy
    x0 = math.floor((mx.min() - pad) / res) * res
    y0 = math.floor((my.min() - pad) / res) * res
    n0 = int(math.ceil((mx.max() + pad - x0) / res))
    n1 = int(math.ceil((my.max() + pad - y0) / res))
    gx, gy = np.meshgrid(x0 + (np.arange(n0) + 0.5) * res, y0 + (np.arange(n1) + 0.5) * res, indexing="ij")
    wx, wy = ox + c * gx - s * gy, oy + s * gx + c * gy
    occ = house.clearance(wx, wy) <= res * 0.5  # (a cell whose centre is within half a cell of a solid)
    inside = np.zeros(occ.shape, bool)  # (outside every room and doorway: the map's unknown, not floor)
    for r in house.rooms:
        inside |= (wx >= r[0]) & (wx <= r[1]) & (wy >= r[2]) & (wy <= r[3])
    for so in house.solids:
        if so.name == "lintel":
            inside |= (np.abs(wx - so.x) <= so.hx) & (np.abs(wy - so.y) <= so.hy)
    return StaticLayer(occ | ~inside, x0, y0, res)


def from_map_dir(map_dir) -> StaticLayer:
    """The robot's vendor map files (map frame): simbench_room1's reader (its GRID_OFFSET was fitted on map 4)."""
    from roplay.runtime.navigation.simbench_room1 import grid_info, occupied_xy

    res, _o, (w, h) = grid_info(map_dir)
    xy = occupied_xy(map_dir)
    if not len(xy):
        raise ValueError(f"no occupied cells in {map_dir}")
    x0 = math.floor((xy[:, 0].min() - 1.0) / res) * res
    y0 = math.floor((xy[:, 1].min() - 1.0) / res) * res
    n0 = int(math.ceil((xy[:, 0].max() + 1.0 - x0) / res))
    n1 = int(math.ceil((xy[:, 1].max() + 1.0 - y0) / res))
    occ = np.zeros((n0, n1), bool)
    i = np.floor((xy[:, 0] - x0) / res).astype(np.int64)
    j = np.floor((xy[:, 1] - y0) / res).astype(np.int64)
    occ[np.clip(i, 0, n0 - 1), np.clip(j, 0, n1 - 1)] = True
    return StaticLayer(occ, x0, y0, res)


def robot_source(env=None):
    """The robot's static layer source for own_goto ($ROPLAY_NAV_OWN_MAP), or None."""
    d = (os.environ if env is None else env).get(MAP_ENV, "")
    if not d:
        return None
    cache = {}

    def load() -> StaticLayer:
        if "s" not in cache:
            cache["s"] = from_map_dir(d)
        return cache["s"]
    return load


class Route:
    """A coarse cost-to-go on the static map to one goal (ROUTE_RES cells, ROUTE_R off the map's walls); `point(start,
    inside)` the farthest-along route cell from start that `inside(xy)` accepts (the planner's window)."""

    def __init__(self, st: StaticLayer, goal: Tuple[float, float]):
        from roplay.runtime.navigation.explore import grid_dijkstra

        k = max(1, int(round(ROUTE_RES / st.res)))
        n0, n1 = st.occ.shape[0] // k, st.occ.shape[1] // k
        coarse = st.occ[:n0 * k, :n1 * k].reshape(n0, k, n1, k).any(axis=(1, 3))
        self.res, self.x0, self.y0 = st.res * k, st.x0, st.y0
        clear = ndimage.distance_transform_edt(~coarse) * self.res
        stand = clear > ROUTE_R
        self.D = np.full(coarse.shape, np.inf)
        self.ok = False
        g = self._cell(goal)
        if g is None:
            return
        gi, gj = np.nonzero(stand)
        if not len(gi):
            return
        kk = int(np.argmin((gi - g[0]) ** 2 + (gj - g[1]) ** 2))
        root = (int(gi[kk]), int(gj[kk]))
        self.D, _, _, _ = grid_dijkstra(stand, np.ones(stand.shape), root, self.res)
        self.ok = True

    def _cell(self, xy) -> Optional[Tuple[int, int]]:
        i = int(math.floor((xy[0] - self.x0) / self.res))
        j = int(math.floor((xy[1] - self.y0) / self.res))
        if 0 <= i < self.D.shape[0] and 0 <= j < self.D.shape[1]:
            return i, j
        return None

    def point(self, start: Tuple[float, float], inside) -> Optional[Tuple[float, float]]:
        """Down the route from start (steepest descent of D, 8-neighbour) to the last cell `inside` accepts; None: no
        route from start (off the map, boxed in on it)."""
        if not self.ok:
            return None
        c = self._cell(start)
        if c is None:
            return None
        got = self._reached(c)
        if got is None:
            return None
        i, j = got
        best = None
        for _ in range(self.D.size):
            xy = (self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res)
            if inside(xy):
                best = xy
            elif best is not None:
                break
            nxt = self._down(i, j)
            if nxt == (i, j):
                break
            i, j = nxt
        return best

    def _reached(self, c: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """c, or the nearest cell the route reaches within 1 m (a start inside the map's padding); None."""
        i, j = c
        if np.isfinite(self.D[i, j]):
            return i, j
        fi, fj = np.nonzero(np.isfinite(self.D))
        if not len(fi):
            return None
        kk = int(np.argmin((fi - i) ** 2 + (fj - j) ** 2))
        if math.hypot(fi[kk] - i, fj[kk] - j) * self.res > 1.0:
            return None
        return int(fi[kk]), int(fj[kk])

    def _down(self, i: int, j: int) -> Tuple[int, int]:
        """The 8-neighbour with the least D (or (i, j))."""
        n0, n1 = self.D.shape
        a0, a1, b0, b1 = max(0, i - 1), min(n0, i + 2), max(0, j - 1), min(n1, j + 2)
        sub = self.D[a0:a1, b0:b1]
        k = np.unravel_index(int(np.argmin(sub)), sub.shape)
        bi, bj = a0 + int(k[0]), b0 + int(k[1])
        return (bi, bj) if sub[k] < self.D[i, j] else (i, j)


__all__ = ["MAP_ENV", "Route", "from_house", "from_map_dir", "robot_source"]
