"""pp-robotpath3 (12-22): a rally with no middle zone refuses, never crashes.

Twin seed 73 of the scorecard's 41-79 batch (rally_scorecard_base.sh, grip B in the sleeve, cap 1.5) set up with the
right gripper resting on the generated booth's counter (SimRobot's random scene; the base 13 cm forward), so the arm
never reached the travel tuck, the torso stance was off, and `zones_for` found no blade point along the end line from
any of 41 IK seeds: `Rally.zones == {}`. `play_rally` then raised KeyError 'middle' in `Rally.route` and failed the
whole rally_eval cell. On the robot the same crash would have left the paddle arm frozen wherever it was."""

import numpy as np
import pytest

from roplay.rally.swing import Limits


@pytest.fixture(scope="module")
def tw():
    from roplay.rally.twin import RallyTwin

    return RallyTwin(seed=2, contact="published")


def _no_zones(tw):
    r = tw.rally
    saved = (r.zones, r._q_zone, getattr(r, "_q_rally_ready", None))
    r.zones, r._q_zone, r._q_rally_ready = {}, {}, None
    return saved


def _restore(tw, saved):
    tw.rally.zones, tw.rally._q_zone, tw.rally._q_rally_ready = saved


def test_route_to_a_missing_zone_is_a_refusal(tw):
    r = tw.rally
    q_t = r._q_cmd()
    saved = _no_zones(tw)
    try:
        path, why = r.route(q_t, "middle")
        assert path is None
        assert not why.ok and why.reason == "out_of_reach"
        assert "middle" in why.detail
        assert r.zone_q("middle") is None
    finally:
        _restore(tw, saved)


def test_play_rally_with_no_middle_zone_aborts_without_moving(tw):
    import roplay.rally.rally_play as rp

    r = tw.rally
    q0 = r._q_cmd()
    t0 = r.robot.now()
    saved = _no_zones(tw)
    try:
        assert rp.ready_pose(r) is None
        rec = rp.play_rally(r, Limits(vel=0.3, acc=6.0, jerk=200.0))
    finally:
        _restore(tw, saved)
    assert rec.outcome == "aborted" and rec.abort_reason == "out_of_reach", rec
    assert "zone" in rec.notes
    assert max(abs(r._q_cmd()[j] - q0[j]) for j in q0) < 1e-12  # nothing commanded
    assert r.robot.now() - t0 < 1e-6
    assert tw.robot.health() == []


def test_play_rally_with_a_preset_ready_pose_but_no_zones_still_refuses(tw):
    """rally_eval --ready sets the ready pose before play (the scorecard's case): still a refusal."""
    import roplay.rally.rally_play as rp

    r = tw.rally
    q_ready = dict(rp.ready_pose(r))
    saved = _no_zones(tw)
    try:
        r._q_rally_ready = q_ready
        rec = rp.play_rally(r, Limits(vel=0.3, acc=6.0, jerk=200.0))
    finally:
        _restore(tw, saved)
    assert rec.outcome == "aborted" and rec.abort_reason == "out_of_reach", rec
    assert np.isfinite(r.robot.now())
