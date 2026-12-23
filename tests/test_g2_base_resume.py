"""base_move.py's resume: the remaining move after a cancel, from TF's odom-in-base_link."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2"))
import g2math  # noqa: E402


def tf_of(pose):
    """What TF would report for odom in base_link when base_link is at pose in odom."""
    x, y, th = pose
    c, s = math.cos(-th), math.sin(-th)
    t = (c * -x - s * -y, s * -x + c * -y, 0.0)  # R(-th) @ -p
    q = (0.0, 0.0, math.sin(-th / 2), math.cos(-th / 2))
    return t, q


@pytest.mark.parametrize("pose", [(0, 0, 0), (1.2, -0.4, 0.7), (-0.3, 2.0, -2.5)])
def test_tf_inverse(pose):
    got = g2math.base_pose_in_odom(*tf_of(pose))
    assert got == pytest.approx(pose, abs=1e-9)


def test_remaining_after_part_of_the_move():
    start = (1.0, 0.5, math.pi / 2)  # facing +y in odom
    goal = g2math.goal_in_odom(start, -0.10, 0.0)  # back up 10 cm
    assert goal == pytest.approx((1.0, 0.4))
    cur = (1.0, 0.46, math.pi / 2)  # cancelled after 4 cm
    assert g2math.remaining_move(goal, g2math.base_pose_in_odom(*tf_of(cur))) == pytest.approx((-0.06, 0.0), abs=1e-9)


def test_remaining_never_longer_than_asked():
    goal = g2math.goal_in_odom((0, 0, 0), 0.10, 0.0)
    rem = g2math.remaining_move(goal, (-0.5, 0.0, 0.0), max_len=0.10)  # odom jumped: don't chase it
    assert math.hypot(*rem) == pytest.approx(0.10)
