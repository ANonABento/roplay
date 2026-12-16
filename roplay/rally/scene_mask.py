"""The empty scene, learned at the start of a stage: which small cells near the arm are always occupied by something
the watch doesn't model (the table's end frame and legs past its fitted footprint, a cable on the robot, furniture),
so the person watch ignores those cells from then on. Any table, any room: nothing here names a scene object.

    mask, why = learn_from_frames(watch, frames, paddle)   # a few seconds with nobody near; None + why if refused
    watch.scene_mask = mask                                # PersonWatch drops points in its cells, per source

Rules (12-15 real data: roplay.rally.watch_replay on the empty-scene recording):
- cells are VOXEL_M (4 cm) in base_link (the base doesn't move during a stage; a stance change = learn again);
- learned from what the watch would cluster (after the table, net, floor, paddle and self-filter drops), per source;
- a cell is masked if its source saw something in it in >= MIN_OCC of the frames ("most frames"), plus the cells
  next to such a core seen in >= GROW_OCC of the frames (range noise spilling one cell, the LiDAR's non-repetitive
  pattern hitting an edge cell only in some scans) -- never a cell with no steady neighbour;
- refused if something moves during the capture: the two halves of the capture disagree on a group of cells, or
  frames still hold clumps near the arm that the mask doesn't explain (someone walking through never builds a core);
- refused if the mask would cover more than MAX_NEAR_FRAC of the stop sphere (person_reach_m around the shoulder):
  the watch must keep seeing that space;
- a person standing partly in masked cells is still a clump from the rest of their body: masked cells are thin
  (an edge, a cable) next to a person's ~0.4 x 0.3 x 1.7 m (tests/test_rally_watch_replay.py injects people into the
  real empty frames on the masked cells).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

VOXEL_M = 0.04  # cell edge: LiDAR range noise ~2 cm (head_depth LIDAR_CLUMP_MIN_M note) fits a 4 cm cell
MIN_OCC = 0.5  # core: something in the cell in at least half the frames
GROW_OCC = 0.05  # a core's neighbour joins at >= 5 % of the frames
MIN_FRAMES = {"head_depth": 30, "lidar_front": 15, "lidar_rear": 15}  # 1 s of head depth, 1.5 s of LiDAR
# occupancy is counted over windows of this many consecutive frames: the LiDAR's non-repetitive scan hits a given 4 cm
# cell of a still surface in only 0.3-0.4 of its 0.1 s scans (12-15 real: the table's end frame cells peaked at 0.41),
# so "most frames" is "most 0.3 s windows" for it (1 - 0.65^3 = 0.73 for such a cell); head depth sees every cell
# in every frame
WINDOW = {"head_depth": 1, "lidar_front": 3, "lidar_rear": 3}
# a cell steady (>= MIN_OCC) in one half of the capture and never seen in the other = it changed (a still object that
# came or went); groups of CHANGE_MIN_CELLS within the near zone refuse the capture. Few windows per half (a 5 s capture:
# 8 LiDAR windows) make "less often" noisy: only "never" counts
CHANGE_MIN_CELLS = 4  # that many changed cells together = something moved (a single cell: an edge flickering)
UNEXPLAINED_FRAC = 0.1  # refuse if more than this share of a source's frames keep a near clump after masking
STOP_R_M = 1.1  # the rally's person_reach_m (rally config): the sphere the cap is about
NEAR_MARGIN_M = 0.4  # unexplained clumps are looked for this far past it (the LiDAR's age cost, watch_timing)
# a still person in the near zone during the capture would be learned as scene: refuse any masked group there that is
# person-sized: > 0.5 m up and > 0.25 m across. 0.5 m covers a crouching (~0.9-1.0 m) or seated (~1.2 m) person, not
# only a standing one; the 12-15 masked things stay under it: the table's end frame ~0.15 m tall, the cable by the robot
# ~0.4 m tall and ~0.15 m across
PERSON_TALL_M, PERSON_WIDE_M = 0.5, 0.25
MAX_NEAR_FRAC = 0.02  # masked volume / stop-sphere volume, at most (12-15 real: see the report's numbers)


def _keys(ijk: np.ndarray) -> np.ndarray:
    ijk = ijk.astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def _unkeys(k: np.ndarray) -> np.ndarray:
    m = (1 << 21) - 1
    return np.stack([(k >> 42) & m, (k >> 21) & m, k & m], 1) - (1 << 20)


def cell_keys(pb: np.ndarray, voxel: float = VOXEL_M) -> np.ndarray:
    return _keys(np.floor(np.asarray(pb, float) / voxel))


@dataclass
class SceneMask:
    keys: Dict[str, np.ndarray]  # source -> sorted int64 cell keys (base_link, VOXEL_M)
    voxel: float = VOXEL_M
    info: Dict[str, object] = field(default_factory=dict)

    def drop(self, source: str, pb: np.ndarray) -> np.ndarray:
        """True for base_link points in this source's masked cells."""
        k = self.keys.get(source)
        if k is None or not len(k) or not len(pb):
            return np.zeros(len(pb), bool)
        q = cell_keys(pb, self.voxel)
        i = np.searchsorted(k, q)
        i[i >= len(k)] = 0
        return k[i] == q

    def centres(self, source: Optional[str] = None) -> np.ndarray:
        ks = [self.keys[source]] if source else list(self.keys.values())
        ks = np.unique(np.concatenate(ks)) if ks else np.zeros(0, np.int64)
        return (_unkeys(ks) + 0.5) * self.voxel


def _residual_keys(watch, frames, paddle) -> Dict[str, List[np.ndarray]]:
    """Per source: each frame's residual cells (what the watch would cluster, without a scene mask)."""
    per: Dict[str, List[np.ndarray]] = {}
    for fr in frames:
        p, R = paddle(fr.joints) if paddle is not None else (None, None)
        _, pb = watch.residual(fr.source, watch.frame_points(fr.source, fr.data, fr.joints), fr.joints, p, R,
                               use_scene=False)
        per.setdefault(fr.source, []).append(np.unique(cell_keys(pb)))
    return per


def windows(per: List[np.ndarray], w: int) -> List[np.ndarray]:
    """Consecutive frames' cells merged w at a time (the last partial window dropped)."""
    if w <= 1:
        return per
    return [np.unique(np.concatenate(per[i:i + w])) for i in range(0, len(per) - w + 1, w)]


def _occ(wins: List[np.ndarray]) -> Dict[int, int]:
    if not wins:
        return {}
    k, c = np.unique(np.concatenate(wins), return_counts=True)
    return dict(zip(k.tolist(), c.tolist()))


def _mask_cells(occ: Dict[int, int], n: int) -> np.ndarray:
    if not occ or not n:
        return np.zeros(0, np.int64)
    keys = np.fromiter(occ.keys(), np.int64, len(occ))
    frac = np.fromiter(occ.values(), float, len(occ)) / n
    core = keys[frac >= MIN_OCC]
    if not len(core):
        return np.zeros(0, np.int64)
    off = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    ring = np.unique((_unkeys(core)[:, None, :] + off[None]).reshape(-1, 3), axis=0)
    ring = _keys(ring)
    grow = keys[(frac >= GROW_OCC) & np.isin(keys, ring)]
    return np.unique(np.concatenate([core, grow]))


def _changed(per: List[np.ndarray]) -> np.ndarray:
    """Cells steady in one half of the capture and (nearly) absent in the other, in groups of >= CHANGE_MIN_CELLS."""
    h = len(per) // 2
    if h < 3:
        return np.zeros(0, np.int64)
    halves = []
    for part in (per[:h], per[h:]):
        k, c = np.unique(np.concatenate(part), return_counts=True)
        halves.append(dict(zip(k.tolist(), (c / len(part)).tolist())))
    a, b = halves
    keys = set(a) | set(b)
    ch = [k for k in keys if max(a.get(k, 0.0), b.get(k, 0.0)) >= MIN_OCC and min(a.get(k, 0.0), b.get(k, 0.0)) == 0.0]
    if len(ch) < CHANGE_MIN_CELLS:
        return np.zeros(0, np.int64)
    ijk = _unkeys(np.array(ch, np.int64))
    lo = ijk.min(0)
    g = np.zeros(ijk.max(0) - lo + 1, bool)
    g[tuple((ijk - lo).T)] = True
    lab, k = ndimage.label(g, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab[tuple((ijk - lo).T)])
    big = sizes[lab[tuple((ijk - lo).T)]] >= CHANGE_MIN_CELLS
    return np.array(ch, np.int64)[big]


def person_sized(cells: np.ndarray, voxel: float = VOXEL_M) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Groups of cell centres that are person-sized: [(min corner, max corner)]. Cells one empty cell apart count as
    together (a sparse LiDAR surface leaves gaps), i.e. 26-connected after one dilation."""
    if not len(cells):
        return []
    ijk = np.floor(cells / voxel).astype(int)
    lo = ijk.min(0) - 1
    g = np.zeros(ijk.max(0) - lo + 2, bool)
    g[tuple((ijk - lo).T)] = True
    lab, k = ndimage.label(ndimage.binary_dilation(g, np.ones((3, 3, 3))), structure=np.ones((3, 3, 3)))
    pl = lab[tuple((ijk - lo).T)]
    out = []
    for c in range(1, k + 1):
        q = cells[pl == c]
        ext = np.ptp(q, axis=0) + voxel
        if ext[2] >= PERSON_TALL_M and max(ext[0], ext[1]) >= PERSON_WIDE_M:
            out.append((q.min(0), q.max(0)))
    return out


def learn_from_frames(watch, frames, paddle: Optional[Callable] = None) -> Tuple[Optional[SceneMask], str]:
    """The mask from a capture with nobody near (frames: watch_replay.Frame-like: .source .data .joints), or
    (None, why) when it refuses. watch: the PersonWatch it is for (its table, shoulder and drops)."""
    per = _residual_keys(watch, frames, paddle)
    n = {s: len(per.get(s, [])) for s in watch.latest}
    short = [s for s in watch.latest if n[s] < MIN_FRAMES.get(s, 15)]
    if short:
        return None, f"too few frames from {short} ({ {s: n[s] for s in short} })"
    wins = {s: windows(per[s], WINDOW.get(s, 1)) for s in watch.latest}
    keys = {s: _mask_cells(_occ(wins[s]), len(wins[s])) for s in watch.latest}
    sh_base = watch.table.to_base(watch.shoulder)
    zone = STOP_R_M + NEAR_MARGIN_M
    for s in watch.latest:
        ch = _changed(wins[s])
        if len(ch):
            d = np.linalg.norm((_unkeys(ch) + 0.5) * VOXEL_M - sh_base, axis=1)
            if (d < zone).sum() >= CHANGE_MIN_CELLS:
                return None, (f"something moved during the capture ({s}: {int((d < zone).sum())} cells came or went "
                              f"within {zone:.1f} m, nearest {d.min():.2f} m)")
    mask = SceneMask(keys)
    cen = mask.centres()
    if len(cen):
        big = person_sized(cen[np.linalg.norm(cen - sh_base, axis=1) < zone])
        if big:
            lo, hi = big[0]
            return None, (f"a person-sized still thing within {zone:.1f} m of the arm (base frame {np.round(lo, 2).tolist()}"
                          f" .. {np.round(hi, 2).tolist()}): clear it (or step away) and capture again")
    near = int(np.sum(np.linalg.norm(cen - sh_base, axis=1) < STOP_R_M)) if len(cen) else 0
    frac = near * VOXEL_M ** 3 / (4 / 3 * np.pi * STOP_R_M ** 3)
    mask.info = {"cells": {s: int(len(k)) for s, k in keys.items()}, "near_cells": near,
                 "near_frac": round(float(frac), 4), "frames": n}
    if frac > MAX_NEAR_FRAC:
        return None, f"the mask would cover {frac * 100:.1f} % of the stop sphere (max {MAX_NEAR_FRAC * 100:.0f} %)"
    # what's left: every frame again with the mask; clumps near the arm that it doesn't explain = not steady
    old = getattr(watch, "scene_mask", None)
    watch.scene_mask = mask
    try:
        left: Dict[str, float] = {}
        for s in watch.latest:
            fs = [f for f in frames if f.source == s]
            hits = 0
            for fr in fs:
                p, R = paddle(fr.joints) if paddle is not None else (None, None)
                pts = watch.find_source(fr.source, fr.data, fr.joints, p, R)
                hits += any(np.linalg.norm(q.pos_table_m - watch.shoulder) < STOP_R_M + NEAR_MARGIN_M for q in pts)
            left[s] = hits / max(1, len(fs))
    finally:
        watch.scene_mask = old
    mask.info["unexplained"] = {s: round(v, 3) for s, v in left.items()}
    bad = {s: v for s, v in left.items() if v > UNEXPLAINED_FRAC}
    if bad:
        return None, (f"clumps near the arm the capture can't explain in {sorted(bad)} "
                      f"({ {s: round(v, 2) for s, v in bad.items()} } of frames): someone or something moving")
    return mask, (f"masked {mask.info['cells']} cells ({frac * 100:.2f} % of the stop sphere); "
                  f"unexplained {mask.info['unexplained']}")
