"""The capture session's printed mat: A4 sheets laid on the table, each a frame of ArUco markers around a plain middle
with labelled crosses where items go. The sheets are the ground truth for the eyes: the markers say where each sheet
lies (from the colour image alone, PnP), the crosses say where each item's centre is -- no tape measure.

- Each sheet is located on its own (its own marker ids), so sheets don't need to line up with each other.
- Only the border carries markers: the middle stays plain so the pattern doesn't feed the segmenter or the depth.
- Print at 100 % ("actual size", no fit-to-page): the 100 mm bar on each sheet must measure 100 mm; if it doesn't,
  pass the measured length to `scale_from_bar` (every marker and cross scales with it).

Sheet frame: origin at the sheet's centre, x along the long side (to the right as printed), y along the short side
(up as printed), z out of the paper; metres. Item spots: `spots()` -> {"A1": (x, y), ...} in the sheet's frame.

    from roplay.perception import fiducial_mat as M
    M.render_pdf("out/fiducials/mat_a4.pdf")            # scripts/fiducial_mat.py
    poses = M.locate_sheets(color_bgr, K, dist)        # {sheet: (R, t, rms_px, n_markers)} camera <- sheet
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PAGE_W, PAGE_H = 0.297, 0.210  # A4 landscape, m
MARKER = 0.035  # m, marker side (black border included)
MARGIN = 0.012  # m, page edge to the marker (most printers' unprintable rim is ~4-6 mm)
DICT = "DICT_4X4_250"
SHEETS = ("A", "B", "C", "D")
PER_SHEET = 8  # markers: 4 corners + 4 mid-edges
SPOT_DX, SPOT_DY = 0.075, 0.065  # m between crosses: 3 x 2 spots per sheet, room for a 7 cm item on each
BAR = 0.100  # m, the check bar


def marker_centres() -> List[Tuple[float, float]]:
    """The 8 marker centres on a sheet (sheet frame): corners, then the middle of each edge."""
    hx = PAGE_W / 2 - MARGIN - MARKER / 2
    hy = PAGE_H / 2 - MARGIN - MARKER / 2
    return [(-hx, hy), (hx, hy), (hx, -hy), (-hx, -hy), (0.0, hy), (hx, 0.0), (0.0, -hy), (-hx, 0.0)]


def marker_ids(sheet: str) -> List[int]:
    i = SHEETS.index(sheet)
    return list(range(i * PER_SHEET, (i + 1) * PER_SHEET))


def marker_corners(cx: float, cy: float, side: float = MARKER) -> np.ndarray:
    """A marker's 4 corners in the sheet frame, in OpenCV's order (top-left, top-right, bottom-right, bottom-left
    as printed, i.e. y up), z = 0."""
    h = side / 2
    return np.array([[cx - h, cy + h, 0], [cx + h, cy + h, 0], [cx + h, cy - h, 0], [cx - h, cy - h, 0]], float)


def spots(sheet: Optional[str] = None) -> Dict[str, Tuple[float, float]]:
    """The labelled item spots: '<sheet><n>' -> (x, y) in that sheet's frame, n = 1..6 left to right, top row first."""
    out = {}
    for s in ([sheet] if sheet else SHEETS):
        n = 1
        for y in (SPOT_DY / 2, -SPOT_DY / 2):
            for x in (-SPOT_DX, 0.0, SPOT_DX):
                out[f"{s}{n}"] = (x, y)
                n += 1
    return out


def scale_from_bar(measured_mm: float) -> float:
    """The printer's scale (1.0 = exact) from the 100 mm bar as measured."""
    return float(measured_mm) / (BAR * 1e3)


def _dictionary():
    import cv2

    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))


def render_pdf(path: str, dpi: int = 600) -> str:
    """One A4 landscape page per sheet (A-D): markers, crosses with labels, the 100 mm bar, the sheet's letter."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    d = _dictionary()
    px = int(round(MARKER / 0.0254 * dpi))
    with PdfPages(path) as pdf:
        for s in SHEETS:
            fig = plt.figure(figsize=(PAGE_W / 0.0254, PAGE_H / 0.0254))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.set_xlim(-PAGE_W / 2, PAGE_W / 2)
            ax.set_ylim(-PAGE_H / 2, PAGE_H / 2)
            ax.set_aspect("equal")
            ax.axis("off")
            for mid, (cx, cy) in zip(marker_ids(s), marker_centres()):
                img = cv2.aruco.generateImageMarker(d, mid, px)
                h = MARKER / 2
                ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                          extent=(cx - h, cx + h, cy - h, cy + h))
            for name, (x, y) in spots(s).items():
                a = 0.008
                ax.plot([x - a, x + a], [y, y], "k-", lw=0.6)
                ax.plot([x, x], [y - a, y + a], "k-", lw=0.6)
                ax.text(x + 0.004, y + 0.004, name, fontsize=9, color="0.35")
            y0 = -PAGE_H / 2 + MARGIN + MARKER + 0.010
            ax.plot([-BAR / 2, BAR / 2], [y0, y0], "k-", lw=1.2)
            for xb in (-BAR / 2, BAR / 2):
                ax.plot([xb, xb], [y0 - 0.003, y0 + 0.003], "k-", lw=1.2)
            ax.text(0, y0 + 0.004, "100 mm: check after printing (print at 100 %, no fit-to-page)", fontsize=6,
                    ha="center", color="0.35")
            ax.text(-PAGE_W / 2 + MARGIN + MARKER + 0.008, PAGE_H / 2 - MARGIN - 0.012, f"sheet {s}", fontsize=14,
                    color="0.25")
            pdf.savefig(fig)
            plt.close(fig)
    return path


def locate_sheets(color_bgr: np.ndarray, K: np.ndarray, dist: Optional[np.ndarray] = None, scale: float = 1.0,
                  min_markers: int = 3) -> Dict[str, Tuple[np.ndarray, np.ndarray, float, int]]:
    """Each sheet seen with >= min_markers markers: (R, t, reprojection rms px, markers used), camera <- sheet
    (x_cam = R @ x_sheet + t), from the colour image alone. `scale`: the printer's (scale_from_bar)."""
    import cv2

    det = cv2.aruco.ArucoDetector(_dictionary(), cv2.aruco.DetectorParameters())
    gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY) if color_bgr.ndim == 3 else color_bgr
    corners, ids, _ = det.detectMarkers(gray)
    out: Dict[str, Tuple[np.ndarray, np.ndarray, float, int]] = {}
    if ids is None:
        return out
    found = {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    for s in SHEETS:
        obj, img = [], []
        for mid, (cx, cy) in zip(marker_ids(s), marker_centres()):
            if mid in found:
                obj.append(marker_corners(cx * scale, cy * scale, MARKER * scale))
                img.append(found[mid])
        if len(obj) < min_markers:
            continue
        O, I = np.concatenate(obj), np.concatenate(img).astype(float)
        ok, rvec, tvec = cv2.solvePnP(O, I, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(O, I, K, dist, rvec, tvec)
        proj, _ = cv2.projectPoints(O, rvec, tvec, K, dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - I) ** 2, axis=1))))
        out[s] = (cv2.Rodrigues(rvec)[0], tvec.reshape(3), rms, len(obj))
    return out


def spot_in_camera(sheet_pose: Tuple[np.ndarray, np.ndarray, float, int], spot_xy: Sequence[float],
                   height: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """A spot (or a point `height` above it, e.g. an item's centre) in the camera frame."""
    R, t = sheet_pose[0], sheet_pose[1]
    return R @ np.array([spot_xy[0] * scale, spot_xy[1] * scale, height]) + t
