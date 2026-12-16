"""The drive posture (roplay.runtime.navigation.drive_posture, nav4 12-15): torso upright + chest carry before a drive,
the crouch again after arriving; one checked joint plan at natural speeds, never with the wheels moving, behind
ROPLAY_DRIVE_POSTURE=1. Twin only (SimRobot + the fake vendor GDK); no robot."""

from __future__ import annotations

import math
import threading
import types

import pytest

from roplay.runtime.navigation import drive_posture as dp


# --- pure rules ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gaps, bad", [
    ([0.10, 0.08, 0.05, 0.10], False),  # clear all the way
    ([0.10, 0.02, 0.10], True),  # dips in the middle
    ([0.011, 0.02, 0.03, 0.05, 0.10], False),  # starts by an item, only moves away
    ([0.011, 0.022, 0.015, 0.03, 0.10], True),  # moves away, then back toward it before it's clear
    ([0.10, 0.05, 0.03, 0.025, 0.02], False),  # closes in on a stance that is itself close
    ([0.10, 0.02, 0.03, 0.02], True),  # closes in, backs off, closes again
    ([0.02, 0.015, 0.02], True),  # never clear and closer than both ends
])
def test_world_gap_may_be_close_only_leaving_or_arriving(gaps, bad):
    assert (dp.world_close(gaps, dp.GAP) is not None) == bad


def test_segment_speeds_hold_the_torso_to_the_makers_gesture_speed():
    from roplay.embodiment.profile import load_profile

    P = load_profile("agibot_g2_omnipicker")
    body, arm = dp.body_joints(P)[1], dp.arm_joints(P)[0]
    wps = [{body: 0.0, arm: 0.0}, {body: 1.5, arm: 0.5}, {body: 1.5, arm: 2.0}]
    sd, acc = dp.segment_speeds(P, wps, 1.0, arm_vel=1.5, arm_acc=2.0)
    # segment 1: the torso leads (1.5 rad) -> its own natural speed; segment 2: the arm alone at its class speed
    assert sd[0] == pytest.approx(dp.TORSO_VEL) and sd[1] == pytest.approx(1.5)
    assert acc == pytest.approx(min(dp.TORSO_ACC, 2.0))
    sd_half, acc_half = dp.segment_speeds(P, wps, 0.5, arm_vel=1.5, arm_acc=2.0)
    assert sd_half[0] == pytest.approx(0.5 * dp.TORSO_VEL) and acc_half == pytest.approx(0.25 * acc)


def test_split_keeps_the_path_and_marks_the_original_waypoints():
    wps = [{"a": 0.0, "b": 0.0}, {"a": 0.35, "b": 0.1}, {"a": 0.35, "b": 0.0}]
    out, keep = dp.split(wps, 0.1)
    assert keep == [0, 4, 5] and out[keep[1]] == pytest.approx(wps[1]) and out[-1] == wps[-1]
    assert all(max(abs(b[j] - a[j]) for j in b) <= 0.1 + 1e-9 for a, b in zip(out[:-1], out[1:]))


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(dp.FLAG_ENV, raising=False)
    moved = []
    driver = types.SimpleNamespace(posture=types.SimpleNamespace(at_drive=lambda: False, stand=moved.append))
    assert not dp.enabled() and dp.before_drive(driver) is None and dp.after_job(driver) is None and not moved


# --- the twin --------------------------------------------------------------------------------------------------------
def _start():
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

    return _snapshot_joints(SNAPSHOT)


@pytest.mark.parametrize("scene", ["open", "demo_table"])
def test_twin_rehearsal_stands_and_crouches_clear_of_body_and_table(scene):
    """From the real crouch (11-30 snapshot, hands out over the table): stand + chest carry, hold, crouch back with
    the arms kept tucked. In the open, and at the demo table at its measured dock distance with its two items
    (the worst case: the right hand starts 1.1 cm from the can)."""
    from roplay.runtime.g2.carry_pose_test import DEMO_TABLE, _open_floor
    from roplay.sim.tabletop import load

    meas = load(DEMO_TABLE) if scene == "demo_table" else _open_floor(load(DEMO_TABLE))
    rec = dp.rehearse(meas, _start(), scale=1.0)
    assert rec["ok"], rec
    st, cr = rec["stand"], rec["crouch"]
    assert st["check"]["self_gap"] >= dp.GAP and cr["check"]["self_gap"] >= dp.GAP
    assert st["reach_now"] <= 0.40  # the chest carry upright: inside the 0.40 m footprint
    assert cr["check"]["world_gap"] >= dp.GAP  # tucked arms crouching at the table stay off it
    assert rec["hits"] == []


@pytest.fixture
def lane(monkeypatch):
    """real_nav on the fake vendor + a SimRobot as its arms, NavTools wired by the lane, the flag on."""
    from roplay.runtime.g2.carry_pose_test import DEMO_TABLE, _open_floor
    from roplay.runtime.navigation.fake_vendor import fake_driver
    from roplay.runtime.navigation.nav_tools import NavTools
    from roplay.runtime.navigation.places import PlaceMap
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    monkeypatch.setenv(dp.FLAG_ENV, "1")
    d, w, g = fake_driver(supervised=True)
    r = SimRobot(scene=to_scene(_open_floor(load(DEMO_TABLE))), start_joints=_start(), sensor_noise=False)
    posture = dp.attach(d, r, scale=1.0, say_log=lambda s: None)
    said = []
    tools = NavTools(PlaceMap("t"), d, on_done=said.append)
    guard = types.SimpleNamespace()
    dp.wire_lane(d, tools, guard)
    yield types.SimpleNamespace(d=d, w=w, r=r, dp=posture, tools=tools, said=said, guard=guard)
    d.close()
    w.close()


def test_go_to_stands_before_the_wheels_and_crouches_after_arriving(lane):
    L = lane
    first_goal = {}
    send = L.d.v.normal_navi

    def spy(goal):  # the stance when the first wheel command leaves
        first_goal.setdefault("stance", L.dp.at_drive())
        first_goal.setdefault("moving", L.dp.moving)
        return send(goal)
    L.d.v.normal_navi = spy
    p0 = L.w.true
    L.tools.places.teach("door", (1.0, 0.0, 0.0))
    assert L.tools.go_to("door").status == "done"
    L.tools.wait(60)
    assert first_goal == {"stance": True, "moving": False}
    assert L.said == ["I'm at the door."] and math.dist(L.w.true[:2], p0[:2]) > 0.9
    q = L.dp.joints()
    assert all(abs(q[j] - v) < dp.AT_TOL for j, v in dp.snapshot_crouch(L.r.profile).items())  # crouched again
    assert L.dp.last["what"] == "crouch" and "error" not in L.dp.last


def test_never_with_the_wheels_moving(lane):
    L = lane
    L.d.mode = "navi"
    why = dp.before_drive(L.d)
    assert why and "wheels still" in why and not L.dp.at_drive()
    L.d.mode = None


def test_a_stop_word_ends_the_posture_move_where_it_is(lane):
    L = lane
    n = {"k": 0}

    def asked():
        n["k"] += 1
        return n["k"] > 3
    L.dp.stop_asked = asked
    why = L.dp.stand()
    assert why and "stopped" in why and not L.dp.at_drive() and not L.dp.moving


def test_the_arm_guard_lets_only_the_posture_move_through(lane):
    L = lane
    hold = threading.Event()
    L.tools._start("go_to:x", lambda cancel: hold.wait(5) and None, lambda r: "")
    try:
        assert L.guard.base_busy() == "go_to:x"
        L.dp.moving = True
        assert L.guard.base_busy() is None
        L.dp.moving = False
        assert L.guard.base_busy() == "go_to:x"
    finally:
        hold.set()
        L.tools.wait(5)


def test_a_refused_drive_doesnt_stand_up_first(lane):
    """Review nav4: the posture runs after every other refusal in preflight. Before the fix a drive refused for the
    speed rule (not supervised at the ceiling), no LiDAR or no localisation first stood the robot up for ~8 s."""
    L = lane
    L.d.supervised = False  # go_to (normal_navi at 0.7 m/s) is refused at the 0.3 ceiling unsupervised
    why = L.d.preflight(nav=True)
    assert why and "supervised" in why.lower()
    assert not L.dp.at_drive() and "what" not in L.dp.last  # nothing moved
    L.d.supervised = True
