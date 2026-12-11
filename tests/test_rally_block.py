"""Stage R2, "block the drive" (roplay.rally.block), in the twin at the robot's own 0.3 rad/s cap (no speed
override anywhere here): the set pose and per-ball push come from the spin-aware contact model, every
rally safety layer stays as it is, and the arm never goes faster than its cap."""

import numpy as np
import pytest

from roplay.rally import ball_physics as bp
from roplay.rally.block import BLOCK_LIM, BlockGame, best_push, nudge, push_dir, push_window
from roplay.rally.schemas import RallyPhase
from roplay.rally.shot_data import local_spin, spin_class
from roplay.rally.sim_launcher import ATTACK, Shot, aim
from roplay.rally.spin_fit import fit_track
from roplay.rally.twin import RallyTwin

FAST_SETUP = dict(point_offsets=((0.0, 0.0),), prior_n=12)


def _twin(seed=1):
    tw = RallyTwin(seed=seed, contact="published", shots=ATTACK)  # the robot's profile: 0.3 rad/s
    tw.rally.predictor = "spin"
    tw.rally.ball_prm = tw.scene.air
    return tw


@pytest.fixture(scope="module")
def block_twin():
    tw = _twin()
    game = BlockGame(tw.rally, **FAST_SETUP)
    assert game.set_for("middle") is not None
    return tw, game


def test_best_push_takes_the_middle_of_the_widest_window():
    pushes = np.round(np.arange(0, 0.51, 0.05), 2)
    ok = np.array([0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0], bool)
    u, s = best_push(ok, np.full(len(ok), 0.75), pushes)
    assert u == pytest.approx(0.30) and s > 0
    assert best_push(np.zeros(len(ok), bool), np.zeros(len(ok)), pushes)[0] is None


def test_a_topspin_block_needs_less_push_than_a_flat_ball():
    """The published rubber's grip turns topspin into a jump off the face: a still face returns a heavy
    topspin ball a flat one at the same speed doesn't."""
    prm = bp.BallParams()
    p, v, n = np.array([-1.25, 0.0, 0.30]), np.array([-3.2, 0.0, 0.3]), np.array([[1.0, 0.0, 0.0]])
    pushes = np.round(np.arange(0, 0.51, 0.05), 2)
    top, _ = push_window(p, v, 160 * bp.topspin_axis(v), n, prm, pushes)
    flat, _ = push_window(p, v, np.zeros(3), n, prm, pushes)
    assert top[0].any() and (not flat[0].any() or np.argmax(top[0]) < np.argmax(flat[0]))


def test_set_pose_push_and_small_moves(block_twin):
    tw, game = block_twin
    r, zs = tw.rally, game.sets["middle"]
    assert r.gate.pose(zs.q).ok and r.gate.pose(zs.q_hit).ok
    assert 0.05 < zs.push_max <= 0.5  # what 0.28 rad/s gives along the face there (rally doc: <= ~0.5)
    dq, s = push_dir(r.kin, r.table, zs.q_hit, zs.face)
    assert 0.5 < s < 2.5  # m/s of blade per rad/s
    b = r.table.to_table(r.kin.fk(zs.q_hit)[0])
    q = nudge(r.kin, r.table, zs.q_hit, b + np.array([0.0, 0.02, 0.0]), zs.face)  # 2 cm across the face
    assert q is not None
    assert np.linalg.norm(r.table.to_table(r.kin.fk(q)[0]) - b - [0, 0.02, 0]) < 0.005
    assert max(abs(q[j] - zs.q_hit[j]) for j in q) < 0.1
    assert nudge(r.kin, r.table, zs.q_hit, b + np.array([0.0, 0.8, 0.0]), zs.face) is None  # not a small move


def test_blocks_return_drives_under_the_cap_and_keep_every_safety_invariant(block_twin):
    tw, game = block_twin
    r = tw.rally
    others = tw.robot.profile.groups["body"] + tw.robot.profile.groups["head"] + tw.robot.profile.arms["left"].joints
    untouched = tw.robot.commanded_positions(others)
    cmds = []

    def hook(now):
        tw.tick(now)
        cmds.append(np.array(tw.robot.commanded_positions(r.names)))

    r.on_tick = hook
    try:
        res = [game.play("middle") for _ in range(5)]
    finally:
        r.on_tick = tw.tick
    assert tw.robot.profile.control.max_joint_vel_rad_s == pytest.approx(0.3)
    assert BLOCK_LIM.vel < 0.3
    step = np.abs(np.diff(np.array(cmds), axis=0)).max() * r.rate
    assert step <= 0.3 + 1e-6, step  # every command under the robot's own cap
    assert tw.robot.health() == []
    assert tw.min_table_clear >= tw.cfg.table_clearance_m and tw.min_net_clear >= tw.cfg.net_clearance_m
    assert tw.robot.commanded_positions(others) == untouched
    assert tw.paddle_peak_play <= 0.6  # a block, not a swing
    assert all(x.outcome in ("returned", "return_out", "robot_missed") for x in res), [(x.outcome, x.notes) for x in res]
    returned = sum(1 for t in tw.truths[-5:] if t.paddle_contact is not None and
                   any(g == "table_top" and tt > t.contact_t and x > 0 for tt, g, x in t.touch_x))
    assert returned >= 2, [(x.outcome, x.notes) for x in res]


def test_a_person_in_reach_refuses_the_point(block_twin):
    tw, game = block_twin
    before = tw.robot.commanded_positions(tw.rally.names)
    tw.persons.script = [(0.0, 1e9, tw.gate.shoulder_table + np.array([0.5, 0.0, 0.0]))]
    try:
        r = game.play("middle")
    finally:
        tw.persons.script = []
    assert r.outcome == "aborted" and r.abort_reason == "person_in_reach"
    assert tw.robot.commanded_positions(tw.rally.names) == before


def test_a_stop_word_in_play_stops_smoothly(block_twin):
    tw, game = block_twin
    rally = tw.rally
    said = {"done": False}

    def hook(now):
        tw.tick(now)
        if rally.phase == RallyPhase.POINT and not said["done"]:
            said["done"] = True
            rally.reflex.heard("stop!")

    rally.on_tick = hook
    try:
        r = game.play("middle")
    finally:
        rally.on_tick = tw.tick
    assert r.outcome == "aborted" and r.abort_reason == "voice_stop_word", (r.outcome, r.notes)
    assert tw.robot.health() == []


def test_balls_over_the_fast_ball_limit_are_held_still(block_twin):
    tw, game = block_twin
    keep = tw.cfg.max_safe_ball_speed_ms
    tw.rally.cfg.max_safe_ball_speed_ms = 1.0  # every ball is "fast"
    peak0 = tw.paddle_peak_play
    tw.paddle_peak_play = 0.0
    try:
        game.play("middle")  # set pose already there: nothing should move in play
        game.last = None
        game.play("middle")
    finally:
        tw.rally.cfg.max_safe_ball_speed_ms = keep
    assert game.last is None  # no plan
    assert tw.paddle_peak_play < 0.02, tw.paddle_peak_play
    tw.paddle_peak_play = max(peak0, tw.paddle_peak_play)


def test_spin_prior_mean_centres_a_short_fit():
    """With only a few frames the spin is barely observable: the fit stays at the prior's centre (the
    attack the robot asked for) instead of zero."""
    prm = bp.BallParams()
    w = 150 * bp.topspin_axis(np.array([-6.0, 0, 0]))
    ts, ps, *_ = bp.fly(np.array([1.5, 0.0, 0.25]), np.array([-6.0, 0.0, 0.6]), w, 0.1, prm)
    sel = slice(0, len(ts), 17)
    sig = np.full(len(ts[sel]), 0.01)
    x0, _ = fit_track(ts[sel], ps[sel], sig, prm, spin_sigma=40.0)
    x1, _ = fit_track(ts[sel], ps[sel], sig, prm, spin_sigma=40.0, spin_mean=(140.0, 0.0))
    assert abs(x1[6] - 150) < abs(x0[6] - 150)


def test_dm_spin_carries_over_to_an_aimed_shot():
    rng = np.random.default_rng(0)
    v = np.array([-5.5, 0.4, 0.8])
    sh = Shot(np.array([1.6, 0.0, 0.3]), v, "dm", spin=120 * bp.topspin_axis(v) + np.array([0, 0, 30.0]))
    loc = local_spin(sh)
    assert loc[0] == pytest.approx(120, abs=1) and loc[1] == pytest.approx(30, abs=1) and spin_class(loc) == "top"
    s = aim(np.array([-1.25, 0.0, 0.30]), rng, (5.3, 5.8), spin_kind="local", spin_mag=tuple(loc), prm=bp.BallParams())
    assert s is not None
    assert local_spin(s)[0] == pytest.approx(loc[0], abs=1) and local_spin(s)[1] == pytest.approx(loc[1], abs=1)


def test_every_zone_has_a_set_whose_push_stroke_keeps_off_the_joint_limits():
    """12-06: the backhand set's follow-through ended on joint 2's limit and the gate refused every R1 backhand
    push. At the R1 kit's stand and setup every zone now has a set whose whole stroke (RUN back to 1.5 x
    FOLLOW past) keeps SET_JOINT_MARGIN inside every joint's safe range (the backhand's point moves inward)."""
    from roplay.rally import block as B

    tw = RallyTwin(seed=2, stand_name="rally_stand", contact="published")
    tw.rally.predictor = "spin"
    game = BlockGame(tw.rally, **FAST_SETUP)
    prof = tw.rally.kin.profile
    for z in tw.rally.zones:
        zs = game.set_for(z)
        assert zs is not None, z
        for s in (-B.RUN, 0.0, B.FOLLOW, 1.5 * B.FOLLOW):
            q = {j: zs.q_hit[j] + zs.dq[j] * s for j in zs.q_hit}
            for j, v in q.items():
                lo, hi = prof.safe_range(j)
                assert lo + B.SET_JOINT_MARGIN - 1e-9 <= v <= hi - B.SET_JOINT_MARGIN + 1e-9, (z, j, s, v)
    assert abs(game.sets["backhand"].point[1]) <= abs(tw.rally.zones["backhand"][1]) + 1e-9
