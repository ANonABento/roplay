"""Ping pong scene physics (spec gate 1): ITTF bounce, no tunnelling through the 12 mm blade."""

import numpy as np
import pytest

from roplay.sim.ping_pong_scene import BALL_R, PingPongScene

FACING_PLUS_X = np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])  # blade x, y (handle axis), normal


def test_table_bounce_from_30cm_is_ittf():
    sc = PingPongScene()
    sc.launch([0.3, 0.0, 0.30 + BALL_R], [0, 0, 0])
    z = []
    for _ in range(900):
        sc.step(0.001)
        z.append(sc.ball_pos()[2])
    z = np.array(z)
    first = int(np.argmin(z[:400]))
    assert 0.22 <= z[first:first + 400].max() - BALL_R <= 0.26
    assert [g for _, g in sc.touches][:1] == ["table_top"]


@pytest.mark.parametrize("speed", [5.0, 8.0])
def test_ball_never_tunnels_through_the_blade(speed):
    sc = PingPongScene()
    sc.set_paddle([0.5, 0.0, 0.5], FACING_PLUS_X)
    sc.launch([0.8, 0.0, 0.5], [-speed, 0.0, 0.0])
    for _ in range(300):
        sc.step(0.001)
        assert sc.ball_pos()[0] > 0.5 - 0.006 + BALL_R * 0.5  # never past the blade's face
    assert [g for _, g in sc.touches] == ["blade"]
    assert 0.65 <= sc.ball_vel()[0] / speed <= 0.9  # rubber restitution ~0.8


def test_drag_slows_a_flying_ball():
    sc = PingPongScene()
    sc.launch([0.0, 0.0, 2.0], [6.0, 0.0, 0.0])
    sc.step(0.2)
    assert 5.0 < sc.ball_vel()[0] < 5.9


@pytest.mark.parametrize("speed", [5.0, 8.0])
def test_ball_never_goes_through_the_net(speed):
    sc = PingPongScene()
    sc.set_paddle([5.0, 5.0, 5.0])
    sc.launch([0.5, 0.0, 0.08], [-speed, 0.0, 0.0])
    for _ in range(800):
        sc.step(0.001)
        assert sc.ball_pos()[0] > 0.0
    assert [g for _, g in sc.touches][0] == "net"


def test_spin_bends_the_flight_and_the_table_varies():
    """Topspin dips (lands sooner), backspin floats (later); a damper table bounces lower."""
    from roplay.sim.ping_pong_scene import PingPongScene

    sc = PingPongScene()
    land = {}
    for name, w in (("none", 0.0), ("top", -120.0), ("back", 120.0)):  # flying -x: topspin is w_y < 0
        sc.launch([1.5, 0, 0.3], [-5.5, 0, 1.3], spin=np.array([0.0, w, 0.0]))
        sc.clear_touches()
        for _ in range(500):
            sc.step(0.002)
            if any(g == "table_top" for _, g in sc.touches):
                land[name] = sc.ball_pos()[0]
                break
    assert land["top"] > land["none"] > land["back"], land  # x falls toward the robot
    heights = []
    for damping in (15.0, 40.0):
        sc.set_table(damping)
        sc.launch([-0.6, 0, 0.32], [0, 0, 0])
        up, peak = False, 0.0
        for _ in range(800):
            sc.step(0.001)
            up = up or sc.ball_vel()[2] > 0
            if up:
                peak = max(peak, sc.ball_pos()[2])
                if sc.ball_vel()[2] < 0:
                    break
        heights.append(peak)
    assert heights[0] > heights[1] + 0.02


def test_every_shot_type_lands_on_the_robots_half():
    from roplay.rally.routine import READY_X
    from roplay.rally.sim_launcher import SHOT_TYPES, SimHuman
    from roplay.sim.ping_pong_scene import PingPongScene

    rng = np.random.default_rng(3)
    sc = PingPongScene()
    sc.set_paddle([5, 5, 5])
    for kind in SHOT_TYPES:
        h = SimHuman(rng, mix={kind: 1.0})
        for _ in range(3):
            s = h.shot_at(np.array([READY_X + 0.1, rng.uniform(-0.3, 0.3), 0.30]))
            # a 7-9 m/s drive can't always pass 30 cm over the end line after one bounce: the person
            # then plays it gentle (SimHuman's documented fallback)
            assert s.kind == ("aimed" if kind == "gentle" else kind) or (kind == "fast_drive" and s.kind == "aimed")
            sc.launch(s.start, s.vel, s.spin)
            sc.clear_touches()
            for _ in range(600):
                sc.step(0.002)
                if sc.ball_pos()[0] < READY_X:
                    break
            tt = [g for _, g in sc.touches]
            assert "net" not in tt and tt.count("table_top") == 1, (kind, tt)
