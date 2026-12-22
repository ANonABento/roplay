"""The bin as the tub it is: its rim and sloped walls from its points (fit_tub), the bin for the twin (bin_meas), what
lies inside its rim (moved from roplay/perception/eyes/objects.py, which still offers every name).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from roplay.perception.eyes.objects_common import SeenObject, _min_rect


# --- the bin as the tub it is --------------------------------------------------------------------------
# Robot day 12-05: the bin went to the twin as its points' axis-aligned box (42 x 39 cm, yaw 0) standing
# straight down to the table; the real one is a 37.5 x 27.5 cm tub turned 30 deg whose walls slope in to
# the bottom, so at table level the box was 4-12 cm fatter, and a cube 2.6-3 cm "inside" its wall was shot
# out by the twin. fit_tub: the rim (outer top rectangle) is the smallest rectangle round the top band's
# points (turned as seen), grown to hold the bin's points; the bottom footprint comes from the walls seen
# below the rim's lip: each wall's points (away from the corners), their median distance to the rim's
# edge per height step, a line through those -> where it meets the table. The camera sees the inside of
# the far walls (that face + the wall's thickness is the outside) and the outside of the near ones.
# A wall with too few steps (hidden, behind an item) gives nothing; the bottom is the rim less the smallest
# inset of the walls that do (one tub, its walls lean alike); no wall at all: a box under the rim (too big,
# never too small).
TUB_TOP_BAND = 0.03  # m below the rim's top: the rim's points
TUB_BAND = 0.06  # m in from the rim's edge: a wall's points
TUB_ALONG = 0.7  # share of the wall's half-length (from its middle) used: the corners round off
TUB_LO, TUB_HI = 0.008, 0.75  # wall points from 8 mm over the table to 3/4 of the height (under the rim's lip)
TUB_STEP = 0.01  # m: height steps
TUB_STEP_PTS = 10  # points a step needs
TUB_MIN_STEPS = 4  # steps a wall needs (spanning >= TUB_MIN_SPAN)
TUB_MIN_SPAN = 0.035
TUB_MAX_RMS = 0.004  # m: a wall's line fit
TUB_MAX_LEAN = 0.4  # inset / height above this (22 deg) isn't a wall: not used
RIM_HOLD = 99.5  # % of the bin's points the rim holds (each side grown to its percentile)


def fit_tub(points: np.ndarray, surface_z: float, eye: np.ndarray, height: Optional[float] = None,
            wall: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The bin as a tub from its depth points (floor frame): {centre, yaw, rim (x, y), height, bottom (x, y)
    or None (a box), walls: per wall what was fitted}. None if there are too few points for a rim.
    `height`: the bin's height (None: the points' 99th percentile); `wall`: its thickness (the twin's)."""
    from roplay.sim.venue import BIN_WALL

    wall = BIN_WALL if wall is None else wall
    p = np.asarray(points, float)
    if len(p) < 50:
        return None
    z = p[:, 2] - surface_z
    h = float(height) if height else float(np.percentile(z, 99))
    top = z > float(np.percentile(z, 99)) - TUB_TOP_BAND
    if top.sum() < 30:
        return None
    cxy, yaw, size = _min_rect(p[top, :2], trim=1.0)
    c, s = math.cos(yaw), math.sin(yaw)
    d = p[:, :2] - cxy
    uv = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
    # grown to hold the bin's points (a rim corner a trim cut, a lip lower than the band)
    lo = np.minimum(-size / 2, np.percentile(uv, 100 - RIM_HOLD, axis=0))
    hi = np.maximum(size / 2, np.percentile(uv, RIM_HOLD, axis=0))
    mid = (lo + hi) / 2
    cxy = cxy + np.array([c * mid[0] - s * mid[1], s * mid[0] + c * mid[1]])
    uv -= mid
    half = (hi - lo) / 2
    de = np.asarray(eye[:2], float) - cxy
    euv = np.array([c * de[0] + s * de[1], -s * de[0] + c * de[1]])
    walls: Dict[str, Dict[str, Any]] = {}
    used: List[float] = []  # the insets of the walls that gave one
    for name, k, sg in (("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1)):
        w = sg * uv[:, k]  # out through this wall
        o = uv[:, 1 - k]
        outer = bool(sg * euv[k] > half[k])  # the camera is outside this wall: it sees its outer face
        sel = (np.abs(o) < TUB_ALONG * half[1 - k]) & (w > half[k] - TUB_BAND) & (z > TUB_LO) & (z < TUB_HI * h)
        zs, ws = [], []
        for z0 in np.arange(TUB_LO, TUB_HI * h, TUB_STEP):
            kk = sel & (z >= z0) & (z < z0 + TUB_STEP)
            if kk.sum() >= TUB_STEP_PTS:
                zs.append(float(np.median(z[kk])))
                ws.append(float(np.median(w[kk])) - half[k])
        rec: Dict[str, Any] = {"face": "outer" if outer else "inner", "steps": len(zs), "points": int(sel.sum())}
        walls[name] = rec
        if len(zs) < TUB_MIN_STEPS or zs[-1] - zs[0] < TUB_MIN_SPAN:
            rec["used"] = False
            continue
        A = np.c_[np.ones(len(zs)), zs]
        (c0, slope), *_ = np.linalg.lstsq(A, np.asarray(ws), rcond=None)
        rms = float(np.sqrt(np.mean((A @ [c0, slope] - ws) ** 2)))
        foot = float(c0) + (0.0 if outer else wall)  # the outer face where it meets the table, from the rim's edge
        inset = max(0.0, -foot)
        ok = rms < TUB_MAX_RMS and slope > -0.05 and inset < TUB_MAX_LEAN * h
        rec.update(slope=round(float(slope), 4), inset=round(inset, 4), rms=round(rms, 4), used=bool(ok))
        if ok:
            used.append(inset)
    if not used:
        bottom, how = None, "no wall seen well enough: a box under the rim"
    else:
        # the smallest inset of the walls seen, all round (one tub, its walls lean alike): the fattest
        # bottom they allow. A near wall's outside reads deeper (12-05: 4-5 cm, its foot rounds in to the
        # table) than the far walls' insides (1-2 cm): the bottom never comes out smaller than any wall says
        ins = min(used)
        names = [n for n, r in walls.items() if r.get("used")]
        how = f"smallest inset of the walls seen ({', '.join(names)})"
        bottom = (float(max(2 * half[0] - 2 * ins, 4 * wall)), float(max(2 * half[1] - 2 * ins, 4 * wall)))
    return {"centre": (float(cxy[0]), float(cxy[1])), "yaw": float(yaw), "rim": (float(2 * half[0]), float(2 * half[1])),
            "height": h, "bottom": bottom, "how": how, "walls": walls}


def bin_meas(b: SeenObject, eye: np.ndarray):
    """The bin for the twin (sim/tabletop.BinMeas): the tub fitted to its points (fit_tub; its height the
    object's), else (too few points, placed flat) its box as before."""
    from roplay.sim.tabletop import BinMeas

    f = None if b.flat or b.points is None else fit_tub(b.points, b.surface_z, eye, height=b.extents[2])
    if f is None:
        return BinMeas(x=b.pose[0], y=b.pose[1], size=(b.extents[0], b.extents[1], b.extents[2]), z=b.surface_z,
                       yaw=b.pose[3])
    return BinMeas(x=f["centre"][0], y=f["centre"][1], size=(f["rim"][0], f["rim"][1], f["height"]), z=b.surface_z,
                   yaw=f["yaw"], bottom=f["bottom"],
                   fit={"how": f["how"], "walls": f["walls"],
                        "box_was": [round(float(v), 4) for v in (*b.pose[:2], *b.extents, b.pose[3])]})


BIN_RIM_SLACK = 0.02  # m: what lies in the bin and rises no more than this over its rim isn't an obstacle either


def in_bin_rim(b, x: float, y: float) -> bool:
    """Is (x, y) (a seen object's centre) inside the bin's rim (its outer top rectangle, BinMeas `b`)?"""
    c, s_ = math.cos(b.yaw), math.sin(b.yaw)
    u, v = c * (x - b.x) + s_ * (y - b.y), -s_ * (x - b.x) + c * (y - b.y)
    return abs(u) < b.size[0] / 2 and abs(v) < b.size[1] / 2
