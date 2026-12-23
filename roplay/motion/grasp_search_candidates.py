"""The grasp search's candidates: the sampled grips as arrays, the sampler, grip names and their families, and the
holding cost per candidate (moved from roplay/motion/grasp_search.py, which still offers every name). This module
never imports grasp_search.py."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.motion.grasp_search_common import (BOX_FACE_MAX_DEG, DEEP_MAX_TILT, HEIGHT_LEVELS, HOLD_ACCEL,
                                               HOLD_SLIP_FLOOR, MOUNT_BASE, SIDE_DEPTHS, SIDE_TILTS_DEG,
                                               SIDE_TOP_MIN, SIDE_TURNS_DEG, TOP_DEPTHS, _TOP_OLD, TOP_TURNS_DEG,
                                               _side_tilt_max)

# =========================================================================================================
# Candidates
# =========================================================================================================
@dataclass
class Candidates:
    """Sampled grips, as arrays (base_link frame). Waypoints: pre-grasp, grasp, lift."""

    names: List[str]
    arm: np.ndarray  # index into `arms`
    R: np.ndarray  # (N, 3, 3) gripper rotation: x = y cross z, y = finger opening, z = approach
    grasp: np.ndarray  # (N, 3)
    tilt: np.ndarray  # deg below level (90 = top-down)
    top: np.ndarray  # bool
    height: np.ndarray  # m the grasp point sits above the item's middle
    lean: np.ndarray  # index into the lean options
    arms: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.names)

    def take(self, idx) -> "Candidates":
        idx = np.asarray(idx, int)
        return Candidates([self.names[i] for i in idx], self.arm[idx], self.R[idx], self.grasp[idx], self.tilt[idx],
                          self.top[idx], self.height[idx], self.lean[idx], self.arms)


def _frame(a: np.ndarray, f: np.ndarray) -> np.ndarray:
    z = a / np.linalg.norm(a)
    y = f - np.dot(f, z) * z
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def sample(center_base, height: float, width: float, item_yaw: Optional[float], arms: Sequence[str],
           shoulders: Mapping[str, np.ndarray], footprint: Optional[Sequence[float]] = None,
           leans: Sequence[Mapping[str, float]] = ({},), lean_tags: Sequence[str] = ("",),
           item_tilt: Optional[np.ndarray] = None) -> Candidates:
    """Grips around an upright item (round: item_yaw None; else a box turned item_yaw, footprint its x / y
    size). Names follow the planner's (`side{tilt}@{turn}^{mm}~`, `top...`) so the grip prior's families and
    the grip log read them; a waist-turned candidate carries its lean tag. item_tilt: the rotation that stands the
    item along its own up (on a tilted top, stance.item_tilt_base): every grip in the item's frame, turned with it
    about its centre (a side grip's tilt, a top grip's approach and the grasp height all from the item's axis)."""
    from roplay.motion.stance import SHORT_ITEM, SIDE_FROM_TOP

    c = np.asarray(center_base, float)
    up = np.array([0.0, 0.0, 1.0])
    b = c[:2] - np.asarray(MOUNT_BASE)
    bearing = math.atan2(b[1], b[0])
    hmax = max(0.0, height / 2 - SIDE_TOP_MIN)
    heights = sorted({round(float(v), 3) for v in np.linspace(0.0, hmax, HEIGHT_LEVELS)}) if height > 0 else [0.0]
    if 0 < height < SHORT_ITEM:  # (the old planner's raised grips on a short item, exactly)
        raised = [height / 2 - d for d in SIDE_FROM_TOP if height / 2 - d > 0.003]
        heights = sorted([v for v in heights if all(abs(v - u) > 0.0015 for u in raised)] + raised)
    names, arm_i, Rs, gs, tilts, tops, hs, li = [], [], [], [], [], [], [], []

    def add(name, ai, a, f, g, tilt, top, h, k):
        names.append(name)
        arm_i.append(ai)
        Rs.append(_frame(a, f))
        gs.append(g)
        tilts.append(tilt)
        tops.append(top)
        hs.append(h)
        li.append(k)

    for ai, arm in enumerate(arms):
        heads: List[Tuple[float, str, float]] = []  # (heading, tag, back from the centre)
        if item_yaw is None:
            heads = [(bearing + math.radians(t), f"@{t:+.0f}" if t else "", 0.0) for t in SIDE_TURNS_DEG]
        else:
            sh = np.asarray(shoulders.get(arm, MOUNT_BASE), float)[:2]
            fb = c[:2] - sh
            fbear = math.atan2(fb[1], fb[0])
            for k in range(4):
                h = item_yaw + k * math.pi / 2
                if abs((h - fbear + math.pi) % (2 * math.pi) - math.pi) < math.radians(BOX_FACE_MAX_DEG):
                    half = footprint[k % 2] / 2 if footprint is not None else 0.0
                    heads.append((h, f"@f{k}", max(0.0, half - 0.03)))
        for k, tag in enumerate(lean_tags):
            for h, htag, back in heads:
                hv = np.array([math.cos(h), math.sin(h), 0.0])
                for tilt in SIDE_TILTS_DEG:
                    if tilt > _side_tilt_max():
                        continue
                    r = math.radians(tilt)
                    a = np.array([hv[0] * math.cos(r), hv[1] * math.cos(r), -math.sin(r)])
                    f = np.cross(up, a)
                    f /= np.linalg.norm(f)
                    for deep in SIDE_DEPTHS:
                        if deep and tilt > DEEP_MAX_TILT:
                            continue
                        for dz in heights:
                            g = c - back * hv + deep * hv + dz * up
                            base = f"side{tilt:.0f}{htag}" + (f"^{dz * 1e3:.0f}" if dz else "") + \
                                   (f"d{deep * 1e3:.0f}" if deep else "") + tag
                            for sign, roll in ((1.0, ""), (-1.0, "~")):
                                add(base + roll, ai, a, sign * f, g, tilt, False, dz, k)
            if item_yaw is not None:  # a box: fingers across one pair of faces or the other (the old names)
                yaws = [(item_yaw + j * math.pi / 2, "ab"[j % 2] + ("~" if j >= 2 else "")) for j in range(4)]
            else:  # round: any turn; the old planner's four (and their rolls) keep their names
                yaws = [(bearing + math.radians(t), _TOP_OLD.get(t, f"@{t:.0f}")) for t in TOP_TURNS_DEG]
            if height > 0:
                for yw, ytag in yaws:
                    f = np.array([math.cos(yw), math.sin(yw), 0.0])
                    roll = "~" if ytag.endswith("~") else ""
                    for depth in TOP_DEPTHS:
                        g = c + np.array([0.0, 0.0, max(0.0, height / 2 - depth)])
                        add(f"top{ytag.rstrip('~')}" + (f"v{depth * 1e3:.0f}" if depth != TOP_DEPTHS[0] else "") + tag
                            + roll, ai, np.array([0.0, 0.0, -1.0]), f, g, 90.0, True, max(0.0, height / 2 - depth), k)
    Rs, gs = np.array(Rs), np.array(gs)
    if item_tilt is not None and len(Rs):
        Rs = np.einsum("ij,njk->nik", item_tilt, Rs)
        gs = (gs - c) @ item_tilt.T + c
    return Candidates(names, np.array(arm_i, int), Rs, gs, np.array(tilts, float),
                      np.array(tops, bool), np.array(hs, float), np.array(li, int), list(arms))


_PARSE = re.compile(r"^(?:[a-z]:)?(side|top)(\d*)")


def _family(name: str) -> Tuple[str, float, float]:
    """(side / top, tilt deg, grasp height mm) of a grip name, for avoiding a failed grip's neighbours."""
    n = re.sub(r"^[a-z]:", "", name or "").rstrip("~")
    m = _PARSE.match(n)
    if not m:
        return ("", 0.0, 0.0)
    h = re.search(r"\^(\d+)", n)
    return (m.group(1), 90.0 if m.group(1) == "top" else float(m.group(2) or 0), float(h.group(1)) if h else 0.0)


def near_failed(names: Sequence[str], avoid: Sequence[str]) -> np.ndarray:
    """True for grips next to one that already failed (the same family, tilt within 7 deg and height within
    12 mm): a twin slip / a refused reach usually repeats there. Exact names in `avoid` included."""
    out = np.zeros(len(names), bool)
    if not avoid:
        return out
    from roplay.motion.grip_log import grip_key

    keys = {grip_key(a) for a in avoid}
    fams = [_family(a) for a in avoid]
    for i, n in enumerate(names):
        if grip_key(n) in keys:
            out[i] = True
            continue
        k, t, h = _family(n)
        out[i] = any(k == k2 and abs(t - t2) < 7.0 and abs(h - h2) < 12.0 for k2, t2, h2 in fams if k2)
    return out


ONLY_HEIGHT_TOL = 0.006  # m: a real run's grip may sit this far from the rehearsed one's height on the item


def only_match(C: "Candidates", only: str) -> List[int]:
    """The sampled grip a real run asks for by the rehearsal's name: that name, else the same grip (arm, tilt, turn,
    roll, depth, top tag) at the nearest height within ONLY_HEIGHT_TOL. The height is in the name in mm, from the
    item's measured height: a real run's look of the same item can differ by a hair (twin 12-08: 'r:side60@f0^3'
    rehearsed, '^4' sampled for the real pick, 'grip isn't available')."""
    names = [f"{C.arms[C.arm[i]][0]}:{n}" for i, n in enumerate(C.names)]
    exact = [i for i, n in enumerate(names) if n == only]
    if exact:
        return exact[:1]
    key = lambda n: re.sub(r"\^\d+", "", n)  # noqa: E731
    m = re.search(r"\^(\d+)", only)
    h = float(m.group(1)) / 1e3 if m else 0.0
    same = [i for i, n in enumerate(names) if key(n) == key(only) and abs(C.height[i] - h) <= ONLY_HEIGHT_TOL]
    return sorted(same, key=lambda i: abs(C.height[i] - h))[:1]


def _legacy(name: str) -> str:
    """The planner's own nearest family name for the grip prior (tilts 0/25/50, turns 0/+-35/+-65, top)."""
    k, t, h = _family(name)
    if k == "top":
        return "top"
    n = re.sub(r"^[a-z]:", "", name).rstrip("~")
    tilt = min((0, 25, 50), key=lambda v: abs(v - t))
    m = re.search(r"@([+-]\d+)", n)
    turn = ""
    if m:
        v = float(m.group(1))
        turn = {0: "", 35: "@+35", -35: "@-35", 65: "@+65", -65: "@-65"}[min((0, 35, -35, 65, -65), key=lambda u: abs(u - v))]
    face = re.search(r"@f\d", n)
    deep = re.search(r"d\d+", re.sub(r"@f\d", "", n))  # the depth past the middle (12-15: real_grips keeps it)
    return f"side{tilt}" + (face.group(0) if face else turn) + (f"^{h:.0f}" if h else "") + (deep.group(0) if deep else "")


def hold_cost(m: mujoco.MjModel, item: str, C: "Candidates", centre_base) -> Tuple[np.ndarray, Dict]:
    """Per candidate: the twisting load the item's weight puts on the grip (about the line between the two pads) as a
    share of what the pads' friction resists, over the share of the sliding friction its weight leaves (W_HOLD's
    note). 0 for a grip line through the centre of mass. The item's mass and friction are the twin's (the scene's best
    guess, as the rehearsal holds it); the squeeze is the drive's most (roplay.motion.squeeze.drive). Also a summary
    for the search report. No such body (a test without a scene): zeros."""
    from roplay.motion.squeeze import G, LIFT_ACCEL_M_S2, drive
    from roplay.sim.g2_model import current_grip, grip_mu

    try:
        b = m.body(item).id
    except KeyError:
        return np.zeros(len(C)), {}
    mass = float(m.body_mass[b])
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
    mu = grip_mu(float(m.geom_friction[geoms[0], 0]) if geoms else None)
    _, most = drive()
    slip = mass * (G + LIFT_ACCEL_M_S2) / (2.0 * mu * most)
    left = max(1.0 - slip, HOLD_SLIP_FLOOR)
    twist_max = 2.0 * float(current_grip().pad_torsion) * most
    info = {"mass_kg": round(mass, 3), "slip_share": round(slip, 3), "twist_max_nm": round(twist_max, 3)}
    if not len(C):
        return np.zeros(0), info
    f = C.R[:, :, 1]
    r = np.asarray(centre_base, float)[None, :] - C.grasp
    d = np.linalg.norm(r - (r * f).sum(1)[:, None] * f, axis=1)  # the centre of mass off the grip line
    return mass * HOLD_ACCEL * d / max(twist_max, 1e-9) / left, info
