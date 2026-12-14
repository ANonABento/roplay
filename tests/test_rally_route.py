"""The glide routes keep the paddle >= 14 cm from the table's body (robot-day runbook): tuck -> ready, ready ->
the zones, and the way back to the tuck (12-06: the straight tuck -> ready joint line passed 4.6-5 cm from the
table's end, which the gate allowed -- it was never over the table)."""

import numpy as np
import pytest

from roplay.rally import routine
from roplay.rally.geometry import paddle_corners, table_distance

RUNBOOK_M = 0.14


def _dist(rally, q):
    p, R = rally.kin.fk(q)
    return table_distance(np.array([rally.table.to_table(c) for c in paddle_corners(p, R, rally.cfg)]))


def _planned_min(rally, q0, path, step=0.005):
    nodes, best = [q0] + list(path), np.inf
    for a, b in zip(nodes, nodes[1:]):
        n = max(2, int(np.ceil(max(abs(b[j] - a[j]) for j in b) / step)))
        best = min(best, min(_dist(rally, {j: a[j] + k / n * (b[j] - a[j]) for j in b}) for k in range(n + 1)))
    return best


@pytest.mark.parametrize("stand", ["rally_stand", "twin_stand"])
def test_routes_in_and_back_keep_14cm_from_the_table(stand):
    import roplay.rally.rally_play as rp
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, stand_name=stand, contact="published")
    r = tw.rally
    measured = {"d": np.inf}

    def tick(now):
        tw.tick(now)
        measured["d"] = min(measured["d"], _dist(r, dict(zip(r.names, r.robot.joint_positions(r.names)))))

    r.on_tick = tick
    q_tuck = r._q_cmd()
    q_ready = rp.ready_pose(r)
    # the straight line is what the route must avoid (else this test proves nothing)
    # (at the rally stand the gate alone lets it through: it is never over the table; at the twin stand
    # the gate refuses it)
    assert _planned_min(r, q_tuck, [q_ready]) < RUNBOOK_M
    legs = [(q_ready, "middle")] + [(r.zone_q(z), z) for z in r.zones] + [(q_ready, "middle")]
    for q_t, zone in legs:
        path, why = r.route(q_t, zone)
        assert path is not None, why.detail
        assert _planned_min(r, r._q_cmd(), path) >= RUNBOOK_M, zone
        r.glide(path)
        assert max(abs(r._q_cmd()[j] - q_t[j]) for j in q_t) < 1e-9
    path, why = r.route_home(q_tuck)
    assert path is not None, why.detail
    assert _planned_min(r, r._q_cmd(), path) >= RUNBOOK_M
    r.glide(path)
    assert max(abs(r._q_cmd()[j] - q_tuck[j]) for j in q_tuck) < 1e-9
    assert measured["d"] >= RUNBOOK_M, measured  # glided: the measured joints, every tick
    assert tw.robot.health() == []


def test_route_keeps_the_gate_and_never_goes_closer_than_its_own_endpoints():
    """A target the gate clears but that sits closer than ROUTE_CLEAR_M (a low set pose) is still reachable;
    the route then comes no closer than that endpoint."""
    import roplay.rally.rally_play as rp
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, stand_name="rally_stand", contact="published")
    r = tw.rally
    q_ready = rp.ready_pose(r)
    path, _ = r.route(q_ready, "middle")
    r.glide(path)
    p, R = r.kin.fk(q_ready)
    pt = r.table.to_table(p)
    pt[2] -= 0.08  # lower the blade 8 cm: still over the gate's 12 cm, under the route's 17
    ok, q_low, *_ = r.kin.solve(r.table.to_base(pt), R[:, 2], q_ready)
    assert ok and r.gate.pose(q_low).ok
    d_low = _dist(r, q_low)
    assert d_low < routine.ROUTE_CLEAR_M
    path, why = r.route(q_low, "middle")
    assert path is not None, why.detail
    assert _planned_min(r, r._q_cmd(), path) >= d_low - 0.002
    for a, b in zip([r._q_cmd()] + path, path):
        assert r.gate.path(a, b).ok


def test_route_leaves_a_pose_already_near_the_body_but_never_closer():
    """12-06: a 60 fps twin run stopped the arm where the IK's body model read -13 mm, and every later
    route was refused from there (220 rallies aborted). A route may leave such a pose; it may not come
    closer to the body than its ends. (The body gap is stubbed: its value grows with the distance from
    the start pose, so a route out exists only if the start's own gap is allowed.)"""
    import roplay.rally.rally_play as rp
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, stand_name="rally_stand", contact="published")
    r = tw.rally
    q_ready = rp.ready_pose(r)
    q0 = r._q_cmd()
    seen = []

    def gap(q, _q0=dict(q0)):
        g = -0.013 + 0.5 * max(abs(q[j] - _q0[j]) for j in _q0)
        seen.append(g)
        return g

    r.body_gap = gap
    path, why = r.route(q_ready, "middle")
    assert path is not None, why.detail
    assert min(seen) >= -0.013 - 1e-9
    assert r._gap_need == routine.BODY_GAP_M  # restored after the search


def test_rest_tucks_by_the_route_home():
    import roplay.rally.rally_play as rp
    from roplay.rally.toolbox import RallySkills
    from roplay.rally.twin import RallyTwin
    from roplay.sim.view import TRAVEL

    tw = RallyTwin(seed=2, stand_name="rally_stand", contact="published")
    r = tw.rally
    path, _ = r.route(rp.ready_pose(r), "middle")
    r.glide(path)
    seen = {"d": np.inf}
    r.on_tick = lambda now: (tw.tick(now), seen.update(d=min(seen["d"], _dist(r, dict(zip(r.names, r.robot.joint_positions(r.names)))))))
    out = RallySkills(r).rest()
    assert out.status == "done", out.say
    assert max(abs(r._q_cmd()[n] - TRAVEL[n]) for n in r.names if n in TRAVEL) < 1e-9
    assert seen["d"] >= RUNBOOK_M
