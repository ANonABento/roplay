"""nav5: the replanning drive core (roplay.runtime.navigation.replan) on its live costmap (costmap.py): planning,
keeping a route, the doorway's middle, the recovery ladder (never silent), the lost-person search; the twin bench's
before / after on two scenes; and the wiring into real_nav (follow by the planner, go around) and NavTools on the fake
vendor. No robot."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest

from roplay.runtime.navigation import replan
from roplay.runtime.navigation.base_limits import PED_STOP, Limits
from roplay.runtime.navigation.costmap import HIT_MIN, LiveCostmap, StaticLayer
from roplay.runtime.navigation.replan import (ASK_FOLLOW, ASK_GOAL, ASK_HOLD_S, BACKING, BLOCKED, REPLAN_TRIES, WAIT_S,
                                              Goal, PlannedFollow, ReplanCore, Watch, cut_short, rdp)

DT = 0.05


def wall_with_door(cm: LiveCostmap, x: float = 2.0, door=(-0.45, 0.45), half: float = 3.0) -> StaticLayer:
    """A static layer: a wall at x (0.1 m thick) with a doorway between door[0] and door[1]."""
    res = cm.res
    x0, y0 = -4.0, -4.0
    n = int(8.0 / res)
    xs = x0 + (np.arange(n) + 0.5) * res
    ys = y0 + (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    occ = (X >= x) & (X <= x + 0.1) & (np.abs(Y) <= half) & ~((Y > door[0]) & (Y < door[1]))
    return StaticLayer(occ, x0, y0, res)


def test_rdp_and_cut_short():
    stair = [(0.05 * i, 0.05 * (i // 2 % 2)) for i in range(40)]
    thin = rdp(stair, 0.06)
    assert len(thin) == 2  # a 5 cm staircase under 6 cm: one straight leg
    path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    cut = cut_short(path, PED_STOP)
    assert cut[-1] == pytest.approx((2.0, 0.8))  # 1.2 m short along the path, not along the straight line
    assert cut_short(path, 10.0) == [(0.0, 0.0)]


def test_costmap_needs_two_hits_clears_along_rays_and_keeps_the_person_free():
    cm = LiveCostmap()
    speck = np.array([[1.0, 0.0]])
    cm.add_lidar(0.0, (0.0, 0.0, 0.0), speck)
    assert not cm.occupied(0.0).any()  # one sweep: a noise speck (HIT_MIN)
    for k in range(1, HIT_MIN):
        cm.add_lidar(0.1 * k, (0.0, 0.0, 0.0), speck)
    assert cm.occupied(0.2)[tuple(cm.cell(np.array([1.0, 0.0])))]
    assert not cm.occupied(0.2, keep_out=[(1.0, 0.0, 0.3)]).any()  # the followed person's disc left free
    cm.add_lidar(0.3, (0.0, 0.0, 0.0), np.array([[2.0, 0.0]]))  # a ray through it to something further: carved
    assert not cm.occupied(0.3)[tuple(cm.cell(np.array([1.0, 0.0])))]
    far = LiveCostmap()
    far.add_lidar(0.0, (0.0, 0.0, 0.0), np.array([[1.0, 0.0]]))
    far.add_lidar(0.1, (0.0, 0.0, 0.0), np.array([[1.0, 0.0]]))
    far.add_lidar(0.2, (0.0, 0.0, 0.0), np.zeros((0, 2)), free_base=np.array([[6.0, 0.0]]))  # nothing there now
    assert not far.occupied(0.2).any()


def test_the_window_follows_a_far_goal_and_pulls_it_in():
    cm = LiveCostmap(size_m=4.0)
    g = cm.fit((0.0, 0.0), (10.0, 0.0))
    assert cm.inside(cm.cell(np.array([0.0, 0.0]))) and cm.inside(cm.cell(np.array(g)))
    assert 1.0 < g[0] < 10.0 and g[1] == pytest.approx(0.0)


def test_a_route_through_a_door_keeps_to_its_middle_and_is_cut_short_by_the_gap():
    cm = LiveCostmap()
    cm.static = wall_with_door(cm, door=(-0.35, 0.55))  # a 0.9 m door, its middle at y = 0.10
    core = ReplanCore(cm)
    core.plan(0.0, (0.0, -1.5, 0.0), Goal((4.0, 0.1), tag="g"))
    r = np.array(core.route)
    mid = [p for p in core.planner._samples(core.route) if 2.0 <= p[0] <= 2.1]
    assert mid and max(abs(p[1] - 0.10) for p in mid) <= 0.03, mid  # the doorway's middle within 3 cm
    assert r[-1] == pytest.approx((4.0, 0.1))
    core.plan(0.1, (0.0, -1.5, 0.0), Goal((4.0, 0.1), gap=PED_STOP, tag="g"), force=True)
    from roplay.runtime.navigation.path_follow import path_length

    assert path_length(core.route) - path_length(core.fol.path) == pytest.approx(PED_STOP, abs=0.01)  # along the path


def test_the_kept_route_stays_unless_the_new_one_is_much_cheaper():
    cm = LiveCostmap()
    occ = np.zeros(cm.shape, bool)
    c = cm.cell(np.array([1.5, 0.0]))
    occ[c[0] - 6:c[0] + 6, c[1] - 6:c[1] + 6] = True  # a 0.6 m box straight ahead: two ways round, about equal
    cm.static = StaticLayer(occ, cm.x0, cm.y0, cm.res)
    core = ReplanCore(cm)
    core.plan(0.0, (0.0, 0.0, 0.0), Goal((3.0, 0.0), tag="g"))
    side = np.sign(np.mean([p[1] for p in core.route[1:-1]]))
    for k, gy in enumerate((0.05, -0.05, 0.08, -0.08)):  # the goal wobbles across the middle
        core.plan(0.5 * (k + 1), (0.0, 0.0, 0.0), Goal((3.0, gy), tag="g"))
        assert np.sign(np.mean([p[1] for p in core.route[1:-2]])) == side  # no flip between the two ways


def _held_core(trail: bool):
    cm = LiveCostmap()
    core = ReplanCore(cm)
    goal = Goal((3.0, 0.0), tag="g", ask=ASK_GOAL)
    if trail:
        for i in range(10):
            core._trail_add((-0.5 + 0.05 * i, 0.0, 0.0))
    return core, goal


@pytest.mark.parametrize("trail,boxed", [(True, True), (False, True), (True, False)])
def test_the_ladder_waits_replans_backs_up_then_asks_and_is_never_silent(trail, boxed):
    """boxed: the turn guard refuses every turn too (held at once); not boxed: the base simply doesn't move (a stall)."""
    core, goal = _held_core(trail)
    pose, t, states, said, marks = (0.0, 0.0, 0.0), 0.0, [], [], 0
    held = Watch(stop=True, distance=0.3, turn_blocked=boxed, points=np.array([[0.75, 0.0], [0.75, 0.1]]))
    end = None
    while t < 60.0:
        cmd = core.step(t, DT, pose, goal, held)
        marks = max(marks, len(core.cm.marks))
        states.append(cmd.state)
        if cmd.say:
            said.append((t, cmd.say))
        if cmd.state == BACKING:  # backing: the base moves back along its trail
            pose = (pose[0] - 0.1 * DT, pose[1], pose[2])
        if cmd.done:
            end = (t, cmd)
            break
        t += DT
    assert said and said[0][1] == ASK_GOAL and len(said) == 1  # asked once
    # within ~11 s of being held, ~25 s with a base that doesn't move at all (nav4: 4 minutes, silent)
    bound = (REPLAN_TRIES + 2) * WAIT_S + replan.BACKUP_MAX_S if boxed else 25.0
    assert said[0][0] <= bound + 0.5, said
    assert (BACKING in states) == trail  # back up only along a trail it drove
    assert marks >= 2  # the blocker's points marked
    assert end is not None and end[1].status == "blocked" and end[1].state == BLOCKED
    assert end[0] - said[0][0] == pytest.approx(ASK_HOLD_S, abs=0.2)


def test_a_flickering_watch_does_not_reset_the_ladder():
    core, goal = _held_core(False)
    said, t = [], 0.0
    while t < 30.0 and not said:
        w = Watch(stop=True, distance=0.3) if int(t / DT) % 2 else Watch()
        cmd = core.step(t, DT, (0.0, 0.0, 0.0), goal, w)
        if cmd.say:
            said.append(t)
        t += DT
    assert said and said[0] < 20.0


def test_lost_person_goes_to_the_last_seen_point_looks_then_says_lost():
    cm = LiveCostmap()
    f = PlannedFollow(cm)
    f.start(0.0, (2.0, 0.0))
    pose = (0.0, 0.0, 0.0)
    t, said, states, seek_xy = 0.0, [], [], []
    base_v = 0.0
    while t < replan.SEARCH_BUDGET_S + 5:
        seen = (2.0 + 0.5 * t, 0.0) if t < 1.0 else None  # walks 0.5 m, then gone
        cmd = f.step(t, DT, pose, seen, Watch())
        states.append(cmd.state)
        if cmd.say:
            said.append((t, cmd.say))
        # a unicycle
        base_v = cmd.v
        pose = (pose[0] + base_v * math.cos(pose[2]) * DT, pose[1] + base_v * math.sin(pose[2]) * DT,
                pose[2] + cmd.w * DT)
        if f.phase == replan.SEEKING:
            seek_xy.append(pose[:2])
        if cmd.state == "lost" and abs(cmd.v) < 1e-6:
            break
        t += DT
    assert said and said[-1][1] == "I lost you, so I'll wait here."
    last = f._last
    assert max(p[0] for p in seek_xy) <= last[0] + 0.05  # never past the last-seen point toward someone unseen
    assert "searching" in states


@pytest.mark.parametrize("scene", ["door_45", "low_box"])
def test_twin_bench_the_planner_follows_where_today_s_controller_holds(scene):
    from roplay.runtime.navigation.replan_twin import run

    base, plan = run(scene, "base", 0), run(scene, "planner", 0)
    assert not base["success"] and base["stopped_s"] > 20  # today: held silent (the nav4 review's bug)
    assert plan["success"] and plan["contacts"] == 0 and plan["stopped_s"] < 2.0


def test_twin_bench_a_shut_doorway_is_said_not_held_silently():
    from roplay.runtime.navigation.replan_twin import ASK_BAR_S, run

    r = run("door_shut", "planner", 0)
    assert r["success"] and r["ask_after_s"] <= ASK_BAR_S and any(ASK_FOLLOW in s for s in r["said"])


def test_twin_bench_go_around_a_cart_and_ask_when_the_way_is_shut():
    from roplay.runtime.navigation.replan_twin import run_goal

    ok = run_goal("around_box", 0)
    assert ok["success"] and ok["off_m"] <= 0.05 and ok["contacts"] == 0
    shut = run_goal("around_shut", 0)
    assert shut["success"] and shut["end"] == "blocked" and shut["said"]


# --- on the fake vendor (real_nav) -------------------------------------------------------------------------------------
@pytest.fixture
def made():
    from roplay.runtime.navigation.fake_vendor import fake_driver

    out = []

    def make(**kw):
        d, w, g = fake_driver(**kw)
        out.append((d, w))
        return d, w, g
    yield make
    for d, w in out:
        d.close()
        w.close()


def test_real_nav_follows_by_the_planner_behind_its_flag(made, monkeypatch):
    import time

    from test_real_nav import WalkerSource, _run

    monkeypatch.setenv(replan.FLAG_ENV, "1")
    d, w, g = made(speedup=10)
    d.person = WalkerSource(w, d)
    gaps = []
    th, ev, box = _run(d.follow)
    t0 = w.clock()
    while w.clock() - t0 < 12.0:
        gaps.append(math.dist(d._follow_pose()[:2], d.person.at()))
        time.sleep(0.005)
    ev.set()
    th.join(10)
    r = box["r"]
    assert r.status == "stopped" and r.stop_ms < 50
    assert min(gaps) > PED_STOP - 0.05 and gaps[-1] < 1.7
    assert r.max_speed <= 0.3 + 1e-9 and w.twists > 100
    assert any("plan ms" in e for e in r.events)
    assert d.budget.summary().get("costmap_ms") and d.budget.summary().get("replan_step_ms")


def test_go_around_after_a_blocked_go_to_on_the_fake(made, monkeypatch):
    from roplay.runtime.navigation.fake_vendor import Box
    from roplay.runtime.navigation.nav_tools import AROUND_TOOL, BLOCKED_ASK, NavTools, nav_specs
    from roplay.runtime.navigation.places import PlaceMap

    monkeypatch.setenv(replan.FLAG_ENV, "1")
    d, w, g = made(speedup=3)  # (the planner's ms are wall time: the fake's clock must not outrun them)
    w.obstacles.append(Box(1.4, 0.0))
    said = []
    places = PlaceMap("t_nav5")  # (in memory)
    places.teach("shelf", (2.8, 0.0, 0.0))
    tools = NavTools(places, d, on_done=said.append)
    assert AROUND_TOOL in nav_specs(places, around=tools.can_go_around())
    assert tools.go_around().status == "refused"  # nothing blocked yet
    tools.go_to("shelf")
    tools.wait(120)
    assert tools.current().result.status == "blocked" and BLOCKED_ASK in said[-1]
    assert tools.blocked is not None and tools.blocked["blocker"] is not None
    rc = tools.go_around()
    assert rc.status == "done"
    tools.wait(240)
    r = tools.current().result
    assert r.status == "done", (r.why, r.events[-8:])
    assert r.off[0] <= 0.05 and said[-1] == "I'm at the shelf."
    gap = min(abs(w.map_pose()[0] - 1.4), abs(w.map_pose()[1]))
    assert gap > 0.0 and tools.blocked is None
