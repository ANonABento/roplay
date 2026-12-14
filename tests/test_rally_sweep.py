"""Ping pong Phase 1: the speed sweep's physics and arm-timing models (scripts/play_speed_sweep.py)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "play_speed_sweep", Path(__file__).resolve().parents[1] / "scripts" / "play_speed_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)


def test_table_bounce_matches_ittf():
    """ITTF: a ball dropped from 30 cm bounces to about 23 cm on the table."""
    ts, ps, vs, b = sweep.fly([0.0, 0.0, 0.30 + sweep.BALL_R], [0, 0, 0], 2.0, kz=0.88, stop_after_bounces=2)
    first = b[0]
    apex = ps[first:b[1] if len(b) > 1 else None, 2].max() - sweep.BALL_R
    assert 0.21 <= apex <= 0.25


def test_move_time_limits():
    v, a, j = 1.0, 5.0, 1e9  # effectively no jerk limit: trapezoid
    assert sweep.move_time(1.0, v, a, j) == pytest.approx(1.0 / v + v / a, rel=1e-6)  # cruises
    assert sweep.move_time(0.1, v, a, j) == pytest.approx(2 * math.sqrt(0.1 / a), rel=1e-4)  # triangle
    assert sweep.move_time(0.0, v, a, j) == 0.0
    # a jerk limit only ever slows it; more speed never does
    assert sweep.move_time(0.5, v, a, 40.0) > sweep.move_time(0.5, v, a, 1e9)
    assert sweep.move_time(0.5, 2.0, a, 40.0) <= sweep.move_time(0.5, 1.0, a, 40.0)


def test_gentle_shot_bounces_on_robot_half_and_clears_net():
    rng = np.random.default_rng(3)
    s = sweep.make_shot(rng)
    bounce = s["ps"][s["bounce"]]
    assert -sweep.TABLE_X <= bounce[0] < 0 and abs(bounce[1]) <= sweep.TABLE_Y
    assert 4.5 <= s["speed"] <= 6.0 and s["t_net"] < s["ts"][s["bounce"]]


def test_dead_block_from_the_end_line_falls_short():
    """Why the push matters: a stationary paddle at the end line can't send a gentle ball back over."""
    p = np.array([-1.3, 0.0, 0.25])
    v = np.array([-2.5, 0.0, -0.5])
    V = []
    for n in sweep.NORMALS:
        vn = np.dot(v, n)
        V.append((v - vn * n) * sweep.PADDLE_T - sweep.PADDLE_E * vn * n)
    ok, _ = sweep.landings(p, np.array(V))
    assert not ok.any()
    n, push = sweep.best_return_normal(p, v)
    assert n is not None and push >= 0.5
