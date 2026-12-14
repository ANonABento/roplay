"""The near gate (roplay.social.near_gate): glance when something changed within R since the last glance, at most once
per gap; conversation first; cooldown after a reaction; the robot's own body and invalid depth handled. Fast: synthetic
colour + depth views."""

from dataclasses import replace

import numpy as np
import pytest

from roplay.social.glance import load_policy
from roplay.social.near_gate import (ARMS, COOLDOWN, NEAR_CHANGE, NO_DEPTH, NOTHING_NEARBY, QUIET, RUNNING, NearChangeGate,
                                     NearConfig, NearScheduler, NearView, camera_spec, compare, depth_threshold,
                                     geometric_min_share, make_view)

H, W = 100, 160  # the gate's grid for a 640 x 400 head camera


def _cfg(**kw) -> NearConfig:
    return NearConfig.from_policy(load_policy().near, **kw)


def _view(t=0.0, block=None, z_block=1.5, z_bg=5.0, grey_block=200, grey_bg=90, own=None, z=True):
    g = np.full((H, W), grey_bg, np.uint8)
    d = np.full((H, W), z_bg, np.float32)
    if block is not None:
        r0, r1, c0, c1 = block
        g[r0:r1, c0:c1] = grey_block
        d[r0:r1, c0:c1] = z_block
    return NearView(t, g, d if z else None, own)


def test_min_share_from_geometry():
    intr, size = camera_spec("head_color")
    assert size == (640, 400) and intr[0] == pytest.approx(305.5)
    s = geometric_min_share([0.25, 0.10], 2.5, intr, size)
    assert s == pytest.approx(2 * 305.5 * 305.44 * 0.025 / 6.25 / 256000, rel=1e-6)  # ~0.0029
    assert _cfg().min_share == pytest.approx(s)
    assert _cfg(radius_m=1.25).min_share == pytest.approx(4 * s)  # the part looks bigger nearer
    assert _cfg(min_share=0.01).min_share == 0.01


def test_distance_is_the_range_along_the_ray():
    from roplay.social.near_gate import distance_m, ray_lengths

    rays = ray_lengths(400, 640)
    intr, _ = camera_spec("head_color")
    assert rays[200, 320] == pytest.approx(1.0, abs=1e-3)  # on the axis: z is the distance
    corner = np.sqrt(1 + ((0 - intr[2]) / intr[0]) ** 2 + ((0 - intr[3]) / intr[1]) ** 2)
    assert rays[0, 0] == pytest.approx(corner, rel=0.01) and corner > 1.4
    assert ray_lengths(100, 160)[0, 0] == pytest.approx(rays[0, 0], rel=0.02)  # the grid's own size
    z = np.full((100, 160), 2.0, np.float32)
    assert distance_m(z, _cfg())[0, 0] > 2.8 and np.all(distance_m(z, _cfg(distance="z")) == 2.0)


def test_depth_noise_grows_with_distance():
    c = _cfg()
    th = depth_threshold(np.array([0.5, 1.0, 2.5, 5.0]), c)
    assert th[0] == pytest.approx(c.min_delta_m)  # under the floor near the camera
    assert th[2] == pytest.approx(4 * np.sqrt(2) * 0.005 * 2.5 ** 2)  # 4 sigma of a difference at 2.5 m: 0.18 m
    assert np.all(np.diff(th) >= 0)


def test_a_near_change_counts_a_far_one_does_not():
    c = _cfg()
    still = _view()
    hand_near = _view(block=(20, 60, 40, 60), z_block=1.5)  # 40 x 20 grid px at 1.5 m
    hand_far = _view(block=(20, 60, 40, 60), z_block=3.5)
    assert compare(still, hand_near, c).changed and not compare(still, hand_far, c).changed
    assert compare(still, still, c).share == 0.0


def test_light_alone_or_depth_noise_alone_is_not_a_change():
    c = _cfg()
    ref = _view(block=(0, H, 0, W), z_block=1.5)  # all near (a person filling the view)
    brighter = _view(block=(0, H, 0, W), z_block=1.5, grey_block=240)  # auto-exposure: colour only
    rng = np.random.default_rng(0)
    noisy = _view(block=(0, H, 0, W), z_block=1.5)
    noisy.z = noisy.z + rng.normal(0, 0.005 * 1.5 ** 2, noisy.z.shape).astype(np.float32)  # sensor noise at 1.5 m
    assert not compare(ref, brighter, c).changed and not compare(ref, noisy, c).changed
    assert compare(ref, brighter, replace(c, signal="color")).changed  # colour alone would have glanced


def test_invalid_depth_is_handled():
    c = _cfg()
    ref = _view()
    both_invalid = _view()
    both_invalid.z[:] = 0.0
    assert not compare(both_invalid, both_invalid, c).changed  # no reading anywhere: nothing is near
    covered = _view(block=(0, 60, 0, 100), z_block=0.0, grey_block=20)  # a palm over the lens: no reading, dark
    ck = compare(ref, covered, c)
    assert ck.changed and ck.share == 0.0 and ck.lost > c.rise_share and ck.why == "too close to read"
    arrived = _view(block=(20, 60, 40, 60), z_block=1.5)
    gone = _view(block=(20, 60, 40, 60), z_block=0.0, grey_block=90)  # left; the spot now has no reading
    assert compare(arrived, gone, c).changed  # near in the reference, lost reading, colour changed


def test_the_robots_own_body_is_cut_out():
    c = _cfg()
    own = np.zeros((H, W), bool)
    own[50:, 100:] = True
    ref = _view(own=own)
    arm = _view(block=(50, H, 100, W), z_block=0.6, own=own)  # the robot's arm moved into view
    assert compare(_view(), _view(block=(50, H, 100, W), z_block=0.6), c).changed
    assert not compare(ref, arm, c).changed


def test_gate_starts_from_the_first_view_and_rebases():
    g = NearChangeGate(_cfg())
    person = _view(block=(10, H, 60, 100), z_block=1.6)
    assert not g.check([person]).changed and g.ref is person  # someone already standing still is not news
    moved = _view(block=(10, H, 80, 120), z_block=1.6)
    assert g.check([moved]).changed
    g.rebase()
    assert not g.check([moved]).changed and g.ref is moved
    assert g.check([_view(z=False)]).why == NO_DEPTH


def _sched(**kw):
    return NearScheduler(replace(load_policy(), **kw))


def test_scheduler_one_rule_gap_cooldown_conversation_first():
    s = _sched(quiet_after_s=1.0)  # the rules' order at a short quiet gap; the configured gap: the test below
    still, moved = _view(), _view(block=(20, 80, 40, 70), z_block=1.6)
    assert s.step(0.0, lambda: [still]).why == NOTHING_NEARBY  # the first view: the reference
    assert s.step(0.1, lambda: [still]).why == NOTHING_NEARBY
    g = s.step(0.2, lambda: [moved])
    assert g.go and g.why == NEAR_CHANGE and g.change > 0
    assert s.step(0.3, lambda: [moved]).why == RUNNING
    s.done(moved)
    other = _view(block=(20, 80, 90, 120), z_block=1.6)
    assert s.step(1.0, lambda: [other]) is None  # within the gap: nothing to decide
    assert s.step(2.2, lambda: [other]).go  # the gap passed and it changed since the last glance
    s.done(other)
    s.acted(2.3)
    assert s.step(5.0, lambda: [moved]).why == COOLDOWN
    assert s.step(8.4, lambda: [moved], states=["speaking"]).why == "busy: speaking"
    assert s.step(9.0, lambda: [moved]).why == QUIET
    assert s.step(9.5, lambda: [moved]).go
    s.done(moved)
    assert s.step(12.0, lambda: [other], arms_moving=True).why == ARMS
    assert s.step(12.1, lambda: [other]).why == NOTHING_NEARBY  # after the robot's own motion: the new reference
    assert s.step(12.2, lambda: [_view(z=False)]).why == NO_DEPTH


def test_make_view_shrinks_to_the_grid():
    rgb = np.zeros((400, 640, 3), np.uint8)
    rgb[:, :320] = 255
    z = np.full((400, 640), 2.0, np.float32)
    z[:, 320:] = 0.0
    own = np.zeros((400, 640), bool)
    own[200:, 600:] = True
    v = make_view(1.0, rgb, z, 160, own)
    assert v.grey.shape == (100, 160) and v.z.shape == (100, 160) and v.own.shape == (100, 160)
    assert set(np.unique(v.z)) == {0.0, 2.0}  # nearest: depth never blended across the edge
    assert v.own[60:, 150:].all() and not v.own[:40].any()
    assert make_view(1.0, rgb, None, 160).z is None


def test_bench_replay_glances_on_near_change_only():
    from roplay.social.near_bench import replay_near, within_r

    def shift(i):
        return 20 if i >= 30 else 0  # the near person steps aside at 3 s
    views = [_view(t=round(i * 0.1, 2), block=(20, 80, 40 + shift(i), 70 + shift(i)), z_block=1.6) for i in range(60)]
    far = [_view(t=round(i * 0.1, 2), block=(20, 80, 2 * i, 2 * i + 30), z_block=4.0) for i in range(60)]
    asked = []

    def answer(t):
        asked.append(t)
        return {"kind": "nothing", "gen_tokens": 2, "frames_t": [t - 1.5, t - 0.75, t]}
    r = replay_near({"file": "x.mp4"}, load_policy(), _cfg(), views, answer)
    assert [g["t"] for g in r["glances"]] == [3.0] and asked == [3.0] and not r["missing"]
    assert replay_near({"file": "y.mp4"}, load_policy(), _cfg(), far, answer)["glances"] == []
    assert within_r({"a": 1.0, "b": 3.0, "c": None}, 2.5, {"a": 1.2, "b": None, "c": 0.5}) == (1, 1)


def test_the_quiet_gap_spans_the_pauses_of_a_chat():
    """Robot 12-12: the person's pauses between turns ran 5-12 s; at a 1 s quiet gap the glance ran in each pause
    (46 glances in ~3 min, all 'nothing') and the next turn queued behind it on the one-request Edge-LLM."""
    assert load_policy().quiet_after_s >= 12.0
