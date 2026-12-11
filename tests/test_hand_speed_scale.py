"""One knob for the hand-line speeds (12-10 safety review D5): every hand speed limit goes through timing.tcp_caps,
x hand_speed_scale (configs/motion_timing.yaml, env ROPLAY_HAND_SPEED_SCALE), clamped; 1.0 = as before."""

import numpy as np
import pytest

from roplay.motion import timing as T


def test_the_hand_speed_limit_scales_and_is_clamped(monkeypatch):
    poses = [(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0, 0, 0])), (np.array([0.1, 0.0, 0.0]), np.array([1.0, 0, 0, 0]))]
    Q = np.array([[0.0], [0.2]])
    monkeypatch.delenv("ROPLAY_HAND_SPEED_SCALE", raising=False)
    base = T.tcp_caps(poses, speed=0.1, Q=Q)[0]
    assert T.hand_speed_scale() == 1.0 and base == pytest.approx(0.2)
    monkeypatch.setenv("ROPLAY_HAND_SPEED_SCALE", "2.5")
    assert T.tcp_caps(poses, speed=0.1, Q=Q)[0] == pytest.approx(2.5 * base)
    monkeypatch.setenv("ROPLAY_HAND_SPEED_SCALE", "50")
    assert T.hand_speed_scale() == T.HAND_SCALE_MAX
    monkeypatch.setenv("ROPLAY_HAND_SPEED_SCALE", "-1")
    assert T.hand_speed_scale() == 1.0
