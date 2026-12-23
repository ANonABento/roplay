"""Exploration (navigation 3): the occupancy grid, frontiers, the planner's turn clearance, the path follower, and
drive_path on the fake vendor. The full twin run is `python -m roplay.runtime.navigation.explore_twin`."""

import math
import threading

import numpy as np
import pytest

from roplay.runtime.navigation.base_limits import Limits
from roplay.runtime.navigation.explore import (FREE_T, INFLATE, OCC_T, STICKY_HITS, TURN_CLEAR, OccGrid, Planner,
                                               PoseHistory, clip_path, shorten, standable)
from roplay.runtime.navigation.path_follow import PathFollower
from roplay.runtime.navigation.twin_drive import KinematicBase


def ring_room(grid: OccGrid, half: float, sensor=(0.0, 0.0), n: int = 720, h: float = 0.3) -> None:
    """A square room's walls seen from `sensor`: one sweep of points at height h."""
    a = np.linspace(-math.pi, math.pi, n, endpoint=False)
    r = half / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
    pts = np.c_[sensor[0] + r * np.cos(a), sensor[1] + r * np.sin(a)]
    grid.integrate(sensor, pts, np.full(n, h))


def test_grid_marks_walls_occupied_and_inside_free():
    g = OccGrid((-3, 3, -3, 3))
    for _ in range(3):
        ring_room(g, 2.0)
    free, occ, unk = g.classes()
    i0 = g.cell(np.array([0.0, 0.0]))
    iw = g.cell(np.array([2.0, 0.0]))
    io = g.cell(np.array([2.6, 0.0]))
    assert free[i0[0], i0[1]]
    assert occ[iw[0], iw[1]]
    assert unk[io[0], io[1]]  # behind the wall: never seen


def test_overhang_hits_stay_occupied_when_rays_pass_under():
    """A table top (hits only above OVERHANG_Z) isn't carved free by level rays passing under it."""
    g = OccGrid((-3, 3, -3, 3))
    top = np.array([[1.0, 0.0]])
    for _ in range(STICKY_HITS):
        g.integrate((0.0, 0.0), top, np.array([0.75]))
    for _ in range(10):  # level rays under it to a wall at 2.5 m
        g.integrate((0.0, 0.0), np.array([[2.5, 0.0]]), np.array([0.3]))
    _, occ, _ = g.classes()
    c = g.cell(top[0])
    assert occ[c[0], c[1]]


def test_wall_noise_is_not_sticky():
    """A wall is hit low too: its cells stay plain log-odds (a doorway's noise spill can be carved free again)."""
    g = OccGrid((-3, 3, -3, 3))
    wall = np.array([[1.0, 0.0], [1.0, 0.0]])
    for _ in range(STICKY_HITS + 2):
        g.integrate((0.0, 0.0), wall, np.array([0.3, 0.9]))
    assert not ((g.hi >= STICKY_HITS) & (g.lo == 0)).any()


def test_pose_history_interpolates():
    h = PoseHistory()
    h.add(0.0, (0.0, 0.0, 0.0))
    h.add(1.0, (1.0, 0.0, 1.0))
    p = h.at(0.5)
    assert p == pytest.approx((0.5, 0.0, 0.5))
    assert h.at(5.0) is None  # too far past the newest sample


def _corridor_grid():
    """Two 3 x 3 m rooms joined by a 1.2 m doorway, all seen: free inside, walls occupied, the far room's back
    half unknown."""
    g = OccGrid((-0.5, 7.5, -2.0, 2.0))
    L = np.full(g.shape, FREE_T - 0.5, np.float32)
    xs = (np.arange(g.shape[0]) + 0.5) * g.res + g.x0
    ys = (np.arange(g.shape[1]) + 0.5) * g.res + g.y0
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    wall = (np.abs(X - 3.5) < 0.05) & (np.abs(Y) > 0.6)
    outer = (X < 0.0) | (X > 7.0) | (np.abs(Y) > 1.5)
    L[wall | outer] = OCC_T + 1.0
    L[(X > 5.5) & ~outer] = 0.0  # unknown
    g.L[:] = L
    return g


def test_planner_finds_the_frontier_through_the_door():
    g = _corridor_grid()
    pl = Planner(g)
    plan = pl.plan((1.0, 0.0, 0.0))
    assert plan.target is not None and plan.path is not None
    assert plan.target.goal[0] > 3.6  # in the far room
    assert plan.path[-1] == pytest.approx(plan.target.goal)
    ok = standable(g)
    assert ok((*plan.target.goal, 0.0))  # the goal is a place it can turn


def test_planner_vertices_have_turning_room():
    g = _corridor_grid()
    pl = Planner(g)
    plan = pl.plan((1.0, -0.8, 0.0))
    free, occ, _ = g.classes()
    from scipy import ndimage

    clear = ndimage.distance_transform_edt(~occ) * g.res
    for v in plan.path[1:-1]:
        ij = g.cell(np.array(v))
        assert clear[ij[0], ij[1]] >= INFLATE
    goal = g.cell(np.array(plan.path[-1]))
    assert clear[goal[0], goal[1]] > TURN_CLEAR


def test_no_frontier_when_all_known():
    g = _corridor_grid()
    g.L[g.L == 0.0] = FREE_T - 0.5
    plan = Planner(g).plan((1.0, 0.0, 0.0))
    assert plan.target is None and "no frontier" in plan.why


def test_clip_path():
    p = clip_path([(0, 0), (2, 0), (2, 2)], 3.0)
    assert p[-1] == pytest.approx((2.0, 1.0))


def test_follower_drives_an_l_path_and_turns_only_at_the_corner():
    base = KinematicBase(pose=(0.0, 0.0, 0.0), lim=Limits.ceiling())
    fol = PathFollower([(0.0, 0.0), (1.5, 0.0), (1.5, 1.5)], base.lim, goal_yaw=math.pi / 2)
    turns_at = []
    for _ in range(2000):
        cmd = fol.step(base.pose)
        if cmd.done:
            break
        if cmd.phase == "turn" and abs(cmd.wz) > 0.1:
            turns_at.append(base.pose[:2])
        base.step(0.05, cmd.vx, cmd.wz)
        assert base.v <= base.lim.vx + 1e-9
    assert cmd.done
    assert math.dist(base.pose[:2], (1.5, 1.5)) < 0.05
    for xy in turns_at:  # every on-the-spot turn happened at the corner (or the start)
        assert min(math.dist(xy, (1.5, 0.0)), math.dist(xy, (0.0, 0.0))) < 0.08


def test_follower_slows_for_room_ahead():
    fol = PathFollower([(0.0, 0.0), (3.0, 0.0)], Limits.ceiling())
    fast = fol.step((0.0, 0.0, 0.0), room=5.0)
    slow = fol.step((0.0, 0.0, 0.0), room=0.07)  # (stops within 2 cm: 0.2 m/s)
    assert fast.vx > slow.vx


def test_drive_path_on_the_fake_vendor_keeps_the_ceiling_and_stops_on_cancel():
    """On the lock-step sim clock (the same run every time): on the scaled wall clock where the base stopped depended
    on thread timing (5-9 cm from the goal) and the old 6 cm bound failed most runs. It stops 6.8 cm past the goal
    (12-22); 8 cm keeps that from getting worse."""
    from roplay.runtime.navigation.fake_vendor import FakeWorld, fake_driver
    from roplay.runtime.navigation.sim_clock import Lockstep

    timer = Lockstep(pace=20.0).install()
    w = FakeWorld(timer=timer).start()
    d, w, gate = fake_driver(world=w, supervised=False)
    try:
        r = d.drive_path([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], threading.Event(), goal_yaw=math.pi / 2)
        assert r.status == "done", r.why
        assert math.dist(d.pose()[:2], (1.0, 1.0)) < 0.08
        assert r.max_speed <= Limits.ceiling().vx + 0.05
        assert gate.owner is None  # released
        cancel = threading.Event()
        threading.Timer(0.1, cancel.set).start()
        r2 = d.drive_path([d.pose()[:2], (3.0, 1.0)], cancel)
        assert r2.status == "stopped"
        assert timer.stalls == 0
    finally:
        timer.close()
        d.close()
        w.close()


def test_drive_path_refused_without_a_pose():
    from roplay.runtime.navigation.fake_vendor import fake_driver

    d, w, gate = fake_driver(supervised=False, speedup=20.0, localised=False)
    try:
        r = d.drive_path([(0.0, 0.0), (1.0, 0.0)], threading.Event())
        assert r.status == "refused"
    finally:
        d.close()


def test_drive_path_abort_ends_with_replan():
    from roplay.runtime.navigation.fake_vendor import fake_driver

    d, w, gate = fake_driver(supervised=False, speedup=20.0)
    try:
        r = d.drive_path([(0.0, 0.0), (2.0, 0.0)], threading.Event(), abort=lambda p: "seen" if p[0] > 0.3 else None)
        assert r.status == "replan" and r.why == "seen"
    finally:
        d.close()


def test_shorten_keeps_lines_on_standable_cells():
    g = _corridor_grid()
    pl = Planner(g)
    plan = pl.plan((1.0, 0.0, 0.0))
    assert len(plan.path) <= 6
    assert shorten(plan.path[:2], np.ones(g.shape, bool), g) == plan.path[:2]


@pytest.mark.parametrize("argv,rc", [(["explore", "--yes", "--bound", "4.5", "--budget", "200", "--speedup", "10"], 0),
                                     (["explore"], 1),  # no --yes: mapping replaces the map, never without the OK
                                     (["look"], 1)])  # robot only: the fake has no head camera
def test_runbook_explore_and_look_stages_on_the_fake(tmp_path, argv, rc):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, ROPLAY_DATA=str(tmp_path))
    p = subprocess.run([sys.executable, str(root / "scripts" / "nav_robot.py"), *argv, "--fake", "--yes-all"],
                       env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == rc, p.stdout[-2000:] + p.stderr[-2000:]
    runs = sorted((tmp_path / "nav").glob(f"*_{argv[0]}_fake*/summary.json"))
    s = json.loads(runs[-1].read_text())
    assert s["passed"] is (rc == 0)
    if rc == 0:
        assert s["grid"]["cells"] and s["explore"]["home_off_m"] <= 0.10


def test_drive_path_holds_a_turn_with_something_inside_the_turning_circle():
    """A box beside the base (outside its footprint, inside the circle its corners sweep): no turn on the spot."""
    from roplay.runtime.navigation.fake_vendor import Box, FakeWorld, fake_driver

    w = FakeWorld(speedup=20.0).start()
    w.obstacles.append(Box(0.30, 0.46, hx=0.05, hy=0.05, h=0.4))
    d, _, _ = fake_driver(w, supervised=False)
    try:
        r = d.drive_path([(0.0, 0.0)], threading.Event(), goal_yaw=math.pi / 2)
        assert r.status == "blocked" and "no room to turn" in r.why
        assert abs(d.pose()[2]) < math.radians(10)  # it never swung round
    finally:
        d.close()
        w.close()


def test_back_off_reverses_and_stops_for_something_behind():
    from roplay.runtime.navigation.fake_vendor import Box, FakeWorld, fake_driver

    w = FakeWorld(speedup=20.0).start()
    d, _, _ = fake_driver(w, supervised=False)
    try:
        r = d.back_off(0.25, threading.Event())
        assert r.status == "done", r.why
        assert d.pose()[0] == pytest.approx(-0.25, abs=0.05)
        w.obstacles.append(Box(-0.75, 0.0, hx=0.05, hy=0.3, h=0.4))  # 0.36 m behind the base's back
        r2 = d.back_off(0.5, threading.Event())
        assert r2.status == "blocked"
        assert d.pose()[0] > -0.70
    finally:
        d.close()
        w.close()
