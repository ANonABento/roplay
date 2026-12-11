"""drive.py's logic (no GDK): legs, limits, task states, goals seen from a pose."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2"))
import drive  # noqa: E402


def test_task_parsing():
    assert drive.task("<PNCTaskState id=2, state=8, type=4, message='collision wait time exceeded!'>") == \
        (2, 8, "collision wait time exceeded!")
    assert drive.task("<PNCTaskState id=3, state=2, type=4, message=''>") == (3, 2, "")

    class S:
        id, state, message = 5, 9, ""

    assert drive.task(S()) == (5, 9, "")


def test_legs_and_limits():
    assert drive.legs(0.1, 0, 0) == [(0.1, 0, 0.0)]
    assert drive.legs(0.005, 0, math.radians(1)) == []  # below what the base does
    assert drive.legs(0.1, 0.05, math.radians(30)) == [(0.1, 0.05, 0.0), (0.0, 0.0, math.radians(30))]
    assert drive.check_limits(0.3, 0.3, 0) is None
    assert "limit" in drive.check_limits(0.4, 0.4, 0)
    assert "limit" in drive.check_limits(0, 0, math.radians(120))
    assert drive.check_limits(1.5, 0, math.radians(170), trip=True) is None
    assert drive.check_limits(float("nan"), 0, 0) == "not a number"


def test_relative_to():
    dx, dy, dyaw = drive.relative_to((1.0, 1.0, math.pi / 2), (1.0, 2.0, math.pi))
    assert abs(dx - 1) < 1e-9 and abs(dy) < 1e-9 and abs(dyaw - math.pi / 2) < 1e-9  # straight ahead, then left
    assert abs(drive.wrap(math.radians(350)) - math.radians(-10)) < 1e-9


def test_bad_args_move_nothing(capsys):
    assert drive.main(["drive.py", "move", "1.0", "0"]) == 1  # over the limit: refused before the GDK
    assert '"ok": false' in capsys.readouterr().out
    assert drive.main(["drive.py", "fly"]) == 2
