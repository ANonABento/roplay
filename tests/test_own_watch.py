"""own_watch: our planner's swept check along the commanded motion (sim2-ownnav2). Pure: synthetic points."""

import math

import numpy as np

from roplay.runtime.navigation import own_watch as OW
from roplay.runtime.navigation.watch import FOOTPRINT, strip_distance


def wall(x0, x1, y0, y1, step=0.01):
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step))
    return np.c_[xs.ravel(), ys.ravel()]


def test_open_floor_is_clear_and_a_wall_ahead_holds():
    assert OW.swept_hit(np.zeros((0, 2)), 0.3, 0.0) is None
    ahead = wall(0.55, 0.60, -0.5, 0.5)  # 15 cm past the bumper
    assert OW.swept_hit(ahead, 0.3, 0.0) is not None  # 0.3 m/s needs ~0.22 m to stop
    assert OW.swept_hit(ahead, 0.05, 0.0) is None  # a crawl stops in ~4 cm


def test_the_arc_misses_a_jamb_the_straight_strip_meets():
    """A jamb 0.3 m ahead on the right: the straight strip (the loop's watch before) holds at it; the commanded left
    arc passes it."""
    jamb = wall(0.70, 0.75, -0.42, -0.30)
    assert strip_distance(jamb, (1.0, 0.0)) is not None  # straight: in the way
    assert OW.swept_hit(jamb, 0.15, 0.6) is None  # the arc left: clear


def test_a_turn_on_the_spot_checks_the_corners_sweep():
    """A box beside the front-left corner: turning left into it holds, the turn itself is all the check sees."""
    box = wall(0.25, 0.35, 0.40, 0.48)
    assert OW.swept_hit(box, 0.0, 0.6) is not None
    assert OW.swept_hit(wall(1.5, 1.6, -0.2, 0.2), 0.0, 0.6) is None  # far: clear


def test_points_already_alongside_do_not_count():
    """A self-hit / a wall already inside the padded footprint at the start doesn't hold a straight drive."""
    beside = wall(-0.2, 0.2, FOOTPRINT[2] + 0.005, FOOTPRINT[2] + 0.015)
    assert OW.swept_hit(beside, 0.2, 0.0) is None


def test_limit_falls_back_to_the_turn_or_standing():
    ahead = wall(0.45, 0.50, -0.5, 0.5)
    v, w, why = OW.limit(ahead, 0.3, 0.4)
    assert why is not None and v < 0.3
    hits: list = []
    OW.limit(ahead, 0.3, 0.0, hits)
    assert hits and len(hits[0]) >= OW.MIN_HITS


def test_hooks_band_follows_the_commanded_speed():
    class W:
        distance_fn = None

        @staticmethod
        def stop_band(speed):
            return 1.0
    w = W()
    h = OW.Hooks(w)
    h.install()
    h.set(0.05, 0.0)
    assert w.stop_band(0.7) < 0.1  # the robot's top speed passed in is ignored: our crawl's band
    h.set(0.3, 0.3)
    assert math.isclose(h.curvature(), 1.0)
    h.restore()
    assert w.stop_band(0.7) == 1.0 and w.distance_fn is None
