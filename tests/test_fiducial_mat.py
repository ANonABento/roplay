"""The capture mat: a rendered sheet, seen by a synthetic camera, gives back its pose and its spots."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from roplay.perception import fiducial_mat as M  # noqa: E402


def _sheet_image(sheet, px_per_m=2400):
    """The sheet as printed (markers only), as an image, plus the pixel <- sheet-frame map."""
    W, H = int(M.PAGE_W * px_per_m), int(M.PAGE_H * px_per_m)
    img = np.full((H, W), 255, np.uint8)
    d = M._dictionary()
    side = int(round(M.MARKER * px_per_m))
    for mid, (cx, cy) in zip(M.marker_ids(sheet), M.marker_centres()):
        m = cv2.aruco.generateImageMarker(d, mid, side)
        u0 = int(round((cx + M.PAGE_W / 2) * px_per_m - side / 2))
        v0 = int(round((M.PAGE_H / 2 - cy) * px_per_m - side / 2))
        img[v0:v0 + side, u0:u0 + side] = m
    A = np.array([[px_per_m, 0, M.PAGE_W / 2 * px_per_m], [0, -px_per_m, M.PAGE_H / 2 * px_per_m], [0, 0, 1]])
    return img, A


def test_a_tilted_sheet_is_located_to_a_millimetre():
    img, A = _sheet_image("B")
    K = np.array([[600.0, 0, 640], [0, 600.0, 400], [0, 0, 1]])
    R = cv2.Rodrigues(np.array([np.pi - 0.7, 0.05, 0.1]))[0]  # facing the camera (normal toward it), ~40 deg off square
    t = np.array([0.02, 0.03, 0.62])
    # homography image(sheet plane) -> camera image: K [r1 r2 t] A^-1
    Hm = K @ np.c_[R[:, 0], R[:, 1], t] @ np.linalg.inv(A)
    cam = cv2.warpPerspective(img, Hm, (1280, 800), borderValue=200)
    poses = M.locate_sheets(cam, K)
    assert set(poses) == {"B"}
    R2, t2, rms, n = poses["B"]
    assert n == 8 and rms < 1.0
    assert np.linalg.norm(t2 - t) < 0.002
    p = M.spot_in_camera(poses["B"], M.spots("B")["B5"])
    assert np.linalg.norm(p - (R @ np.r_[M.spots("B")["B5"], 0.0] + t)) < 0.002


def test_spots_and_ids_are_unique():
    s = M.spots()
    assert len(s) == 24 and len({tuple(v) for v in M.spots("A").values()}) == 6
    ids = [i for sh in M.SHEETS for i in M.marker_ids(sh)]
    assert len(ids) == len(set(ids))
    assert M.scale_from_bar(98.0) == pytest.approx(0.98)
