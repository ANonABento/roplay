"""pp6-twinreal: the twin's robot-measured eye / placement options (roplay.rally.twin_real). Fast, no MuJoCo."""

import math
from types import SimpleNamespace

import numpy as np

from roplay.rally.schemas import BallObservation
from roplay.rally.tracker import SimBallTracker
from roplay.rally.twin_real import (EYE_LATENCY_P90_S, EYE_LATENCY_TODAY_S, FLIGHT_MISS_TODAY, FRAME_DROP_TODAY,
                                    PRESETS, RealEye, place_offsets)


def _twin(truths):
    ball = {"p": np.array([1.0, 0.0, 0.3])}
    tr = SimBallTracker(lambda: ball["p"], np.array([-2.0, 0.0, 0.6]), rate_hz=30.0, latency_s=0.05, seed=3)
    return SimpleNamespace(tracker=tr, truths=truths), ball


def _run(tw, secs, step=0.002):
    n, t = 0, 0.0
    while t < secs:
        tw.tracker.capture(t)
        n += len(tw.tracker.poll(t))
        t += step
    return n


def test_measured_constants():
    assert abs(EYE_LATENCY_TODAY_S - 0.076) < 1e-9 and abs(EYE_LATENCY_P90_S - 0.092) < 1e-9
    assert 0.17 < FRAME_DROP_TODAY < 0.19 and 0.8 < FLIGHT_MISS_TODAY < 0.85
    assert PRESETS["twin"] == {"latency": 0.05, "drop": 0.0, "miss": 0.0}


def test_latency_and_drop():
    tw, _ = _twin([object()])
    base = _run(tw, 10.0)
    tw2, _ = _twin([object()])
    eye = RealEye(tw2, latency=0.076, drop=0.18, seed=1).install()
    got = _run(tw2, 10.0)
    assert tw2.tracker.latency == 0.076
    assert 0.76 < got / base < 0.88, (got, base)
    assert abs(eye.stats.summary()["drop_frac"] - 0.18) < 0.04


def test_latency_delays_arrival():
    tw, _ = _twin([object()])
    RealEye(tw, latency=0.2).install()
    tw.tracker.capture(0.0)
    tw.tracker.capture(0.05)
    assert tw.tracker.poll(0.06) == []
    assert all(isinstance(o, BallObservation) for o in tw.tracker.poll(0.3))


def test_flight_miss_is_per_flight():
    truths = []
    tw, _ = _twin(truths)
    eye = RealEye(tw, miss=0.5, seed=2).install()
    seen = []
    t = 0.0
    for k in range(40):  # 40 flights of 0.5 s each
        truths.append(object())
        n = 0
        for _ in range(250):
            tw.tracker.capture(t)
            n += len(tw.tracker.poll(t))
            t += 0.002
        seen.append(n)
    lost = [eye.stats.lost[k] for k in range(40)]
    assert eye.stats.flights == 40 and 8 <= sum(lost) <= 32
    for k in range(1, 40):  # a lost flight yields nothing once the previous flight's latency tail has drained
        if lost[k]:
            assert seen[k] <= 2
        else:
            assert seen[k] >= 10


def test_place_offsets_size_and_repeat():
    for seed in (2, 7, 11):
        ds, dy, dyaw = place_offsets(seed, 0.028, 2.2, salt=1)
        assert abs(math.hypot(ds, dy) - 0.028) < 1e-12 and abs(abs(dyaw) - math.radians(2.2)) < 1e-12
        assert place_offsets(seed, 0.028, 2.2, salt=1) == (ds, dy, dyaw)
        assert place_offsets(seed, 0.028, 2.2, salt=2) != (ds, dy, dyaw)
