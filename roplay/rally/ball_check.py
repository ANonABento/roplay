"""The morning ball check (12-18, pp9-bounce): balls at rest on the robot's half, seen by the head stereo, against the
session's table plane (head depth camera). Nothing moves.

A ball resting on the top has its centre BALL_R over it. `locate_still` finds it in a few stereo pairs (orange blobs
paired along the epipolar line, on the robot's half, near the top, ball-sized for their depth; median over the pairs).
`summarize` turns the spots into the ball-vs-table height error dz (stereo minus truth) per spot, the session's
correction (their median, bounded to +-MAX_DZ_M) and the pass line: every spot within PASS_DZ_M after the correction.
`save` writes it beside the session file (ballcheck.json); `session_dz` reads it back for the play stages, which move
the ball's table frame by -dz (one frame for the ball and the table: what the planner and the EKF see).

On the robot the stereo's metric calibration (stereo_refine: TF baseline + right yaw) should already leave |dz| under
~1.5 cm; the check measures what's left, at the table, where the paddle works.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally.stereo import BALL_R, Blob, StereoRig, decode, find_blobs, triangulate

PASS_DZ_M = 0.015  # each spot after the correction
MAX_DZ_M = 0.05  # the correction is bounded: more than this is a calibration fault, not a residual (FAIL, say so)
MIN_FRAMES = 3  # pairs in which a spot's ball must be found
GAP_PX = 3.0  # left / right rays meet within this (px at the depth) + a share of the blob
SIZE_GATE = (0.5, 2.0)  # blob radius vs the ball's at its depth
FILE = "ballcheck.json"
SPOTS = (("near-left", (-0.7, 0.45)), ("near-centre", (-0.7, 0.0)), ("near-right", (-0.7, -0.45)))  # table x, y (m):
# ~70 cm in from the robot's end line (in view in the stance; where the feeds bounce), left = +y


def _on_half(p: np.ndarray) -> bool:
    return -1.40 < p[0] < 0.0 and abs(p[1]) < 0.80 and -0.12 < p[2] < 0.15


def locate_still(rig: StereoRig, T_cam_table: np.ndarray, pairs: Sequence[Tuple[object, object]], scale: int = 2,
                 near: Optional[Tuple[float, float]] = None) -> Tuple[Optional[np.ndarray], int, float]:
    """(median table-frame centre or None, pairs it was found in, spread (m, max abs deviation of the found ones from the
    median)). pairs: (left, right) images (JPEG bytes or RGB arrays). near: (x, y) to prefer when there are several."""
    R, t = T_cam_table[:3, :3], T_cam_table[:3, 3]
    found = []
    for lb, rb in pairs:
        L, Rr = decode(lb, scale), decode(rb, scale)
        bls, brs = find_blobs(L, scale, max_blobs=12), find_blobs(Rr, scale, max_blobs=12)
        best = None
        for bl in bls:
            for br in brs:
                p, gap = triangulate(rig, bl, br)
                if not (np.isfinite(p).all() and 0.3 < p[2] < 4.0):
                    continue
                if gap > (GAP_PX * scale + 0.3 * max(bl.r_px, br.r_px)) * p[2] / rig.left.fx:
                    continue
                r_exp = rig.left.fx * BALL_R / p[2]
                if not (SIZE_GATE[0] * r_exp <= max(bl.r_px, br.r_px) <= SIZE_GATE[1] * r_exp + 2 * scale):
                    continue
                pt = R @ p + t
                if not _on_half(pt):
                    continue
                cost = gap * rig.left.fx / p[2] + (50 * float(np.hypot(pt[0] - near[0], pt[1] - near[1])) if near else 0.0)
                if best is None or cost < best[0]:
                    best = (cost, pt)
        if best is not None:
            found.append(best[1])
    if len(found) < MIN_FRAMES:
        return None, len(found), float("nan")
    F = np.array(found)
    med = np.median(F, 0)
    return med, len(found), float(np.abs(F - med).max())


def summarize(spots: Dict[str, Optional[np.ndarray]]) -> Dict:
    """Per spot: dz = the centre's height - BALL_R; the correction = median dz (bounded); pass: every spot found and
    within PASS_DZ_M of the correction, and the correction inside the bound."""
    dz = {k: (None if p is None else float(p[2] - BALL_R)) for k, p in spots.items()}
    vals = [v for v in dz.values() if v is not None]
    if not vals:
        return {"dz_m": dz, "correction_m": 0.0, "residual_m": {}, "ok": False, "why": "no ball found at any spot"}
    raw = float(np.median(vals))
    corr = float(np.clip(raw, -MAX_DZ_M, MAX_DZ_M))
    res = {k: (None if v is None else v - corr) for k, v in dz.items()}
    missing = [k for k, v in dz.items() if v is None]
    worst = max(abs(v) for v in res.values() if v is not None)
    ok = not missing and worst <= PASS_DZ_M and abs(raw) <= MAX_DZ_M
    why = None
    if missing:
        why = f"no ball found at {', '.join(missing)}"
    elif abs(raw) > MAX_DZ_M:
        why = (f"the stereo reads the ball {raw * 100:+.1f} cm off the table: more than {MAX_DZ_M * 100:.0f} cm is a "
               f"calibration fault (run `check`; lens / mount changed?), not a residual")
    elif worst > PASS_DZ_M:
        why = f"the spots disagree by up to {worst * 100:.1f} cm after the correction (a tilt between stereo and table?)"
    return {"dz_m": dz, "raw_m": raw, "correction_m": corr, "residual_m": res, "worst_m": worst, "ok": ok, "why": why}


def save(session_file: Path, summary: Dict, spots: Dict[str, Optional[np.ndarray]]) -> Path:
    out = Path(session_file).parent / FILE
    out.write_text(json.dumps({"made": time.strftime("%Y-%m-%dT%H:%M:%S"), "dz_m": summary["correction_m"] if summary["ok"] else 0.0,
                               "ok": summary["ok"], "summary": summary,
                               "spots": {k: (None if p is None else [float(v) for v in p]) for k, p in spots.items()}},
                              indent=1))
    return out


def session_dz(session_file: Optional[Path]) -> float:
    """The session's ball height correction (m, stereo minus truth; 0 if none, or the check failed)."""
    if session_file is None:
        return 0.0
    f = Path(session_file).parent / FILE
    if not f.exists():
        return 0.0
    d = json.loads(f.read_text())
    return float(d.get("dz_m", 0.0)) if d.get("ok") else 0.0


def shifted(T_head_table: np.ndarray, dz: float) -> np.ndarray:
    """The head's table-frame pose with the ball's frame moved by -dz (every sighting dz lower)."""
    T = np.array(T_head_table, float)
    T[2, 3] -= dz
    return T
