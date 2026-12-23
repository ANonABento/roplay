"""Ping pong safety (spec gate 2, v4): the paddle never gets near the table top or the net, the arm
never moves while a person is within reach, the robot's own checks never fault, and in a point the
arm holds still whatever the ball does."""

import numpy as np
import pytest

from roplay.rally.config import RallyConfig
from roplay.rally.geometry import clearances, paddle_corners
from roplay.rally.routine import FACE, READY_X
from roplay.rally.schemas import RallyPhase
from roplay.rally.sim_launcher import aim, miss
from roplay.rally.twin import RallyTwin

CFG = RallyConfig()


def test_corners_cover_blade_and_handle():
    c = paddle_corners(np.zeros(3), np.eye(3), CFG)
    assert c.shape == (16, 3)
    assert np.isclose(c[:, 0].max(), 0.155 / 2) and np.isclose(c[:, 1].min(), -0.155 / 2 - 0.100)


def test_clearances_table_and_net():
    low = paddle_corners(np.array([-1.0, 0.0, 0.05]), np.eye(3), CFG)  # flat-ish over the table, 5 cm up
    tc, nc = clearances(low)
    assert tc < CFG.table_clearance_m and nc > 0.8
    near = paddle_corners(np.array([-0.10, 0.0, 0.4]), np.eye(3), CFG)
    assert clearances(near)[1] < CFG.net_clearance_m
    behind = paddle_corners(np.array([-1.60, 0.0, -0.20]), np.eye(3), CFG)  # under table height, behind its end
    assert clearances(behind)[0] == float("inf")


@pytest.fixture(scope="module")
def twin():
    return RallyTwin(seed=11)


def test_gate_refuses_a_paddle_low_over_the_table(twin):
    ok, q, *_ = twin.kin.solve(twin.table.to_base([READY_X + 0.25, 0.0, 0.06]), twin.table.dir_to_base(FACE),
                               twin.rally.zone_q("middle"))
    r = twin.gate.pose(q)
    assert not r.ok and r.reason == "too_close_to_table"


def test_nothing_moves_with_a_person_in_reach(twin):
    rally = twin.rally
    before = twin.robot.commanded_positions(rally.names)
    twin.persons.script = [(0.0, 1e9, twin.gate.shoulder_table + np.array([0.3, 0.2, 0.0]))]
    try:
        r = rally.play_point("middle")
    finally:
        twin.persons.script = []
    assert r.outcome == "aborted" and r.abort_reason == "person_in_reach"
    assert twin.robot.commanded_positions(rally.names) == before


def test_a_person_stepping_in_mid_glide_holds_the_arm(twin):
    rally = twin.rally
    zone = next(z for z in rally.zones if z != rally.called) if rally.called else "forehand"
    t = twin.robot.now()
    twin.persons.script = [(t + 0.5, 1e9, twin.gate.shoulder_table + np.array([0.4, 0.0, 0.1]))]
    try:
        r = rally.play_point(zone)
        held = twin.robot.commanded_positions(rally.names)
        twin.robot.wait(0.5)
        assert twin.robot.commanded_positions(rally.names) == held  # stays held
    finally:
        twin.persons.script = []
    assert r.outcome == "aborted" and r.abort_reason == "person_in_reach"
    assert twin.robot.health() == []


def test_adversarial_points_keep_every_invariant():
    """Aimed, fast, net, long and wide shots in random zones: no fault, paddle clear of table and net
    on every tick, the arm still through each point, head / torso / left arm never commanded."""
    tw = RallyTwin(seed=5)
    rng = np.random.default_rng(5)
    others = tw.robot.profile.groups["body"] + tw.robot.profile.groups["head"] + tw.robot.profile.arms["left"].joints
    untouched = tw.robot.commanded_positions(others)
    in_point = []

    def watch(now):
        tw.tick(now)
        if tw.rally.phase == RallyPhase.POINT:
            in_point[-1].append(tuple(tw.robot.commanded_positions(tw.rally.names)))

    tw.rally.on_tick = watch
    kinds = ["aimed"] * 8 + ["fast"] * 4 + ["net"] * 3 + ["long"] * 3 + ["wide"] * 4
    rng.shuffle(kinds)
    outcomes = []
    for k in kinds:
        zone = str(rng.choice(list(tw.rally.zones)))
        z = tw.rally.zones[zone]
        if k == "fast":
            tw.next_shot = aim([z[0], z[1], 0.22], rng, speed_range=(6.5, 7.5)) or miss("long", rng)
        elif k in ("net", "long"):
            tw.next_shot = miss(k, rng)
        elif k == "wide":
            tw.next_shot = aim([z[0], z[1] + rng.choice([-0.3, 0.3]), 0.30], rng)
        in_point.append([])
        r = tw.rally.play_point(zone)
        outcomes.append((k, r.outcome))
        assert len(set(in_point[-1])) <= 1, f"arm moved during the point ({k})"
    assert tw.robot.health() == [], tw.robot.health()
    assert tw.min_table_clear >= CFG.table_clearance_m
    assert tw.min_net_clear >= CFG.net_clearance_m
    assert tw.robot.commanded_positions(others) == untouched
    assert all(o != "aborted" for _, o in outcomes), outcomes
    assert sum(o == "blocked" for k, o in outcomes if k == "aimed") >= 6, outcomes
    assert all(o != "blocked" for k, o in outcomes if k in ("net", "long")), outcomes
