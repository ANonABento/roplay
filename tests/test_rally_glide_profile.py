"""The glide's acceleration-bounded timing (roplay.rally.glide_profile, pp-robotpath2 12-22): the same checked legs,
joint speed under the glide's, acceleration bounded through the corners (the min-jerk sweep turned its corners in one
tick: 50-190 rad/s^2 in the twin's glides to ready)."""

import numpy as np
import pytest

from roplay.rally import glide_profile as G

NAMES = [f"j{i}" for i in range(7)]
RATE = 100.0


def _paths(seed=0, n=12):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        k = int(rng.integers(2, 6))
        yield [{j: float(x) for j, x in zip(NAMES, rng.uniform(-1, 1, 7) * rng.uniform(0.05, 1.0))} for _ in range(k)]
    z = {j: 0.0 for j in NAMES}  # the wiggle: out, back through, out the other way (reversals)
    yield [z, {**z, "j6": 0.2}, {**z, "j6": -0.2}, z]


def _stream(nodes, S):
    """The commanded stream: held at the start, the samples, held at the end."""
    Q = [[nodes[0][j] for j in NAMES]] * 3 + [[s[j] for j in NAMES] for s in S]
    return np.array(Q + [Q[-1]] * 3)


def _on_legs(nodes, q, tol=1e-9):
    Q = np.array([[n[j] for j in NAMES] for n in nodes])
    best = np.inf
    for a, b in zip(Q, Q[1:]):
        d = b - a
        u = 0.0 if not d.any() else float(np.clip(np.dot(q - a, d) / np.dot(d, d), 0, 1))
        best = min(best, float(np.abs(q - (a + u * d)).max()))
    return best <= tol


@pytest.mark.parametrize("smooth", [True, False])
@pytest.mark.parametrize("vel", [0.3, 1.0, 1.5])
def test_on_the_legs_under_the_speed_and_the_acceleration(vel, smooth):
    for nodes in _paths():
        S = G.accel_samples(nodes, NAMES, vel, RATE, acc=8.0, smooth=smooth)
        Q = _stream(nodes, S)
        assert np.allclose(Q[-1], [nodes[-1][j] for j in NAMES])  # ends on the last waypoint exactly
        assert all(_on_legs(nodes, np.array([s[j] for j in NAMES])) for s in S)  # no corner cut
        v = np.abs(np.diff(Q, axis=0)).max(axis=1) * RATE
        a = np.abs(np.diff(Q, 2, axis=0)).max(axis=1) * RATE * RATE
        assert v.max() <= 0.95 * vel + 1e-6, v.max()
        assert a.max() <= 1.75 * 8.0, a.max()  # (a corner tick: its turn share + the ramp into or out of it)


def test_the_old_sweep_turned_corners_in_one_tick_the_new_ones_take_about_as_long():
    worst_old, t_old, t_acc, t_smooth, arrive = 0.0, 0.0, 0.0, 0.0, 0.0
    for nodes in _paths(seed=1):
        old = G.minjerk_samples(nodes, NAMES, 1.5, RATE)
        acc = G.accel_samples(nodes, NAMES, 1.5, RATE, acc=8.0)
        smooth = G.accel_samples(nodes, NAMES, 1.5, RATE, acc=8.0, smooth=True)
        worst_old = max(worst_old, float(np.abs(np.diff(_stream(nodes, old), 2, axis=0)).max() * RATE * RATE))
        t_old, t_acc, t_smooth = t_old + len(old) / RATE, t_acc + len(acc) / RATE, t_smooth + len(smooth) / RATE
        q = _stream(nodes, smooth)
        arrive = max(arrive, float(np.abs(q[-4] - q[-5]).max() * RATE))
    assert worst_old > 50.0  # the spikes this replaces
    assert t_acc <= t_old  # trapezoid: the cruise comes sooner than the min-jerk's (the corners' slowing paid for)
    assert t_smooth <= 1.15 * t_old  # smooth: the min-jerk's timing, slowed near the corners (random paths: +9 %)
    assert arrive < 0.02  # smooth: arrives as the min-jerk did (no 8 rad/s^2 braking up to the last tick)


def test_the_switch_and_degenerate_paths(monkeypatch):
    z = {j: 0.0 for j in NAMES}
    assert G.accel_samples([z, dict(z)], NAMES, 1.0, RATE) == []  # nothing to do
    one = {**z, "j0": 1e-4}
    s = G.accel_samples([z, z, one], NAMES, 1.0, RATE)  # a repeated waypoint, a tiny move
    assert s and s[-1]["j0"] == pytest.approx(1e-4)
    nodes = [z, {**z, "j1": 0.5}]
    assert G.PROFILE == "smooth" and G.samples(nodes, NAMES, 1.0, RATE) == G.accel_samples(nodes, NAMES, 1.0, RATE,
                                                                                            smooth=True)
    monkeypatch.setattr(G, "PROFILE", "minjerk")
    assert G.samples(nodes, NAMES, 1.0, RATE) == G.minjerk_samples(nodes, NAMES, 1.0, RATE)
