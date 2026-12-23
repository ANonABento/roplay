"""The twin's table rectangle (eyes/obstacles.table_rect) on a real look where the floor shows past the
table's front edge.

12-08 14:46 (data/robot/eyes_1208_floor_past_edge, the head look of /data/roplay/eyes/20261208_144634):
the robot stood ~9 cm further back than on 12-05, so the head saw the floor just past the table's
front edge. Those floor points lie *under* the table (x 0.6-0.8 m) and the old rule read them as "no
table here", clipping the table to a 0.4 m patch at the left: the red can, blue can, cube and tin in
the middle were all dropped as "past the work table" and the robot said it saw nothing.
A point below the plane now says "no table" where its camera ray crosses the plane.
"""

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes.obstacles import _below_at_crossing, handed_rect, rect_contains, table_rect  # noqa: E402
from roplay.perception.eyes.scene import SupportSurface, build_scene, load_head_frames  # noqa: E402

LOOK = Path(__file__).resolve().parents[1] / "data" / "robot" / "eyes_1208_floor_past_edge"
# where the items stand in this look (x, y, m; from the eyes' own fit with the fix, checked on the image)
ITEMS_1208 = {"red can": (0.793, -0.144), "blue can": (0.616, -0.129), "cube": (0.787, 0.058),
              "tin": (0.654, 0.072), "cloth": (0.683, 0.520), "tape": (0.698, 0.651)}


@pytest.fixture(scope="module")
def view_1208():
    return build_scene(load_head_frames(LOOK))


def test_floor_past_the_front_edge_does_not_clip_the_table(view_1208):
    r = table_rect(view_1208)
    assert r["near_edge_seen"] and abs(r["near_x"] - 0.554) < 0.02
    assert "left" not in r["clipped"]  # the old rule: y 0.44..0.84, clipped far, right, left
    assert r["y1"] - r["y0"] > 1.0
    for rr in (r, handed_rect(view_1208)):  # the table's own (turned ~3 deg) and what the twin gets
        for name, (x, y) in ITEMS_1208.items():
            assert rect_contains(rr, x, y), (name, rr)


def test_the_cans_cube_and_tin_are_raised_regions_over_the_table(view_1208):
    r = table_rect(view_1208)
    cands = [g for g in view_1208.regions if g.candidate]
    for name in ("red can", "blue can", "cube", "tin"):
        x, y = ITEMS_1208[name]
        near = [g for g in cands if np.hypot(*(g.centre[:2] - (x, y))) < 0.05]
        assert near, name
        cx, cy = near[0].centre[:2]
        assert rect_contains(r, cx, cy), name


def test_below_point_moves_to_its_ray_crossing():
    s = SupportSurface(np.array([0.0, 0.0, 1.0]), -0.75, 0.75, np.zeros((3, 2)), 0.5, 0)
    cam = np.array([0.3, 0.0, 1.5])
    P = np.array([[0.8, 0.0, 0.0],   # floor seen past the front edge: crosses the plane at x 0.55
                  [0.7, 0.2, 0.76]])  # on the table: unchanged
    Q = _below_at_crossing(P, s.above(P), s, cam)
    assert np.allclose(Q[0], [0.55, 0.0, 0.0]) and np.allclose(Q[1], P[1])


def test_the_rect_is_plain_python_for_the_scene_file(view_1208):
    """12-11: `border_masked` was a numpy float and the scene write (yaml.safe_dump) crashed on every look where the
    S2 check fired (the check carries it into the scene's obstacle note)."""
    import yaml

    r = table_rect(view_1208)
    assert isinstance(r["border_masked"], float)
    yaml.safe_dump({"border_masked": r["border_masked"]})
