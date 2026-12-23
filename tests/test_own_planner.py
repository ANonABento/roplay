"""own_planner: the cost-to-go field and the MPPI on synthetic grids (sim2-ownnav). Pure."""

import math

import numpy as np

from roplay.runtime.navigation import own_planner as P

RES = 0.05


def empty(w=8.0, h=6.0):
    n0, n1 = int(w / RES), int(h / RES)
    return np.zeros((n0, n1), bool), np.zeros((n0, n1), bool)


def box(a, x0, x1, y0, y1, ox=-1.0, oy=-3.0):
    i0, i1 = int((x0 - ox) / RES), int(math.ceil((x1 - ox) / RES))
    j0, j1 = int((y0 - oy) / RES), int(math.ceil((y1 - oy) / RES))
    a[max(i0, 0):i1, max(j0, 0):j1] = True


def drive(grid, start, goal, goal_yaw=None, v_max=0.3, steps=400, seed=0):
    """Close the loop with the measured latency: the twist sent now reaches the wheels 0.15 s later."""
    c = P.Controller(rng=np.random.default_rng(seed))
    pose = list(start)
    queue = [(0.0, 0.0)] * int(round(P.LATENCY_S / P.DT))
    v_now = w_now = 0.0
    trace, why = [tuple(pose)], ""
    f = P.plan(grid, start[:2], goal)
    for k in range(steps):
        if k % 5 == 0:
            f = P.plan(grid, pose[:2], goal)
        v, w, why = c.step(f, tuple(pose), v_now, w_now, v_max, goal_yaw)
        queue.append((v, w))
        va, wa = queue.pop(0)
        pose[2] += wa * P.DT
        pose[0] += va * math.cos(pose[2]) * P.DT
        pose[1] += va * math.sin(pose[2]) * P.DT
        v_now, w_now = v, w
        trace.append(tuple(pose))
        if why == "at goal":
            break
    return trace, why, f


def min_clear(trace, f):
    return min(P.Controller.clear_here(f, p) for p in trace)


def test_speed_cap():
    c = P.speed_cap(np.array([0.0, 0.03, 0.06, 0.2, 0.5, 2.0]), 0.5)
    assert c[0] == 0.0 and c[1] < 0.06
    assert np.all(np.diff(c) >= 0)
    assert abs(c[-1] - 0.5) < 1e-9
    assert 0.08 <= c[2] <= 0.15


def test_open_floor_reaches_the_goal():
    lo, hi = empty()
    g = P.Grid(lo, hi, -1.0, -3.0, RES)
    trace, why, f = drive(g, (0.0, 0.0, 0.0), (3.0, 1.0), goal_yaw=math.pi / 2)
    assert why == "at goal"
    assert math.dist(trace[-1][:2], (3.0, 1.0)) <= P.GOAL_TOL + 0.03
    assert abs(((trace[-1][2] - math.pi / 2) + math.pi) % (2 * math.pi) - math.pi) <= P.YAW_TOL + 0.02


def test_table_top_overhang_is_driven_round_not_under():
    lo, hi = empty()
    box(lo, -1.0, 7.0, -3.0, -2.95)  # walls
    box(lo, -1.0, 7.0, 2.95, 3.0)
    box(hi, 1.5, 2.5, -1.2, 1.2)  # a table top (high band only: legs left out on purpose, the worst case)
    g = P.Grid(lo, hi, -1.0, -3.0, RES)
    trace, why, f = drive(g, (0.0, 0.0, 0.0), (4.0, 0.0))
    assert why == "at goal"
    assert min_clear(trace, f) >= P.MARGIN - 1e-6
    # without the high band it would have gone straight under it
    g2 = P.Grid(lo, np.zeros_like(hi), -1.0, -3.0, RES)
    t2, _, _ = drive(g2, (0.0, 0.0, 0.0), (4.0, 0.0))
    assert max(abs(p[1]) for p in t2) < 0.3 < max(abs(p[1]) for p in trace)


def test_through_an_80cm_door_not_a_70cm_one():
    for width, passes in ((0.80, True), (0.70, False)):
        lo, hi = empty()
        box(lo, 1.95, 2.05, -3.0, -width / 2)
        box(lo, 1.95, 2.05, width / 2, 3.0)
        g = P.Grid(lo, hi, -1.0, -3.0, RES)
        trace, why, f = drive(g, (0.0, 0.1, 0.2), (4.0, 0.0), steps=500)
        assert min_clear(trace, f) >= min(P.MARGIN, P.Controller.clear_here(f, trace[0])) - 1e-6
        assert (trace[-1][0] > 3.5) == passes, (width, why, trace[-1])


def test_boxed_in_goal_stops_short_and_never_touches():
    lo, hi = empty()
    box(lo, 2.0, 2.4, -3.0, 3.0)  # a wall across the room: the goal behind it is unreachable
    g = P.Grid(lo, hi, -1.0, -3.0, RES)
    trace, why, f = drive(g, (0.0, 0.0, 0.0), (4.0, 0.0), steps=200)
    assert trace[-1][0] < 2.0 - P.FOOTPRINT[0]
    assert min_clear(trace, f) >= P.MARGIN - 1e-6


def test_starting_close_to_a_table_backs_out_never_nearer():
    lo, hi = empty()
    box(hi, 0.45, 1.5, -0.6, 0.6)  # a table top 5 cm in front of the bumper
    g = P.Grid(lo, hi, -1.0, -3.0, RES)
    trace, why, f = drive(g, (0.0, 0.0, 0.0), (0.0, 2.0), steps=400)
    c0 = P.Controller.clear_here(f, trace[0])
    assert min_clear(trace, f) >= min(P.MARGIN, c0 - 0.01) - 1e-6
    assert why == "at goal"


def test_plan_is_fast_enough():
    lo, hi = empty(8.0, 8.0)
    box(lo, 2.0, 2.2, -3.0, 1.0)
    g = P.Grid(lo, hi, -1.0, -3.0, RES)
    f = P.plan(g, (0.0, 0.0), (5.0, 0.0))
    assert f is not None and np.isfinite(f.D[g.cell(np.array([0.0, 0.0]))[0], g.cell(np.array([0.0, 0.0]))[1]])
    assert f.ms < 500
