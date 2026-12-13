"""The ball scene's blade between the twin's ticks (12-13 fix, roplay.rally.twin.PADDLE_STEP_FIX): a swinging blade
never reads as at rest to the published contact, and its turn is spread over the tick's chunks."""

import numpy as np

import roplay.rally.twin as twin_mod
from roplay.rally.twin import RallyTwin, _rot_between, _rot_part


def _swing(fix: bool):
    twin_mod.PADDLE_STEP_FIX = fix
    try:
        tw = RallyTwin(seed=3)
        r, sc = tw.rally, tw.scene
        seen = []
        step0 = sc.step

        def step(dt):
            seen.append((np.linalg.norm(sc._paddle_v), np.linalg.norm(sc._paddle_w)))
            step0(dt)

        sc.step = step
        q = r._q_cmd()
        j = r.names[0]
        for k in range(40):  # the shoulder at 0.25 rad/s: the blade moves every tick
            q = dict(q)
            q[j] += 0.25 / r.rate
            r._tick(q)
        return seen[20:]  # once the arm is moving
    finally:
        twin_mod.PADDLE_STEP_FIX = True


def test_a_moving_blade_never_reads_at_rest():
    seen = _swing(True)
    assert seen and min(v for v, _ in seen) > 0.02


def test_the_old_stepping_had_a_still_chunk_every_tick():
    seen = _swing(False)
    assert sum(v < 1e-9 for v, _ in seen) >= len(seen) // 6  # one chunk in every ~5


def test_rotation_share():
    R0 = np.eye(3)
    a = 0.3
    R1 = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    turn = _rot_between(R0, R1)
    assert np.allclose(_rot_part(turn, 1.0) @ R0, R1, atol=1e-9)
    half = _rot_part(turn, 0.5)
    assert np.isclose(np.arctan2(half[1, 0], half[0, 0]), 0.15)
    assert _rot_between(R0, R0) is None and np.allclose(_rot_part(None, 0.5), np.eye(3))
