"""Track B: task structure from glasses video (steps, variants, invariants, two-handed mapping)."""

from roplay.vid2sim.tasks import Step, Take, choose, map_arms, merge, satisfies


def _take(name, steps, **kw):
    t, out = 0.0, []
    for a, item, target, hand, dur in steps:
        out.append(Step(a, item, target, hand, t, t + dur))
        t += dur
    return Take(out, name, **kw)


def _burger_takes():
    # way 1: one hand, open lid, place burger, close lid; way 2: hold the lid open with the left hand
    # while the right puts the burger in (two hands at once); one failed take
    w1 = [("open", "box", "", "right", 1.0), ("pick", "burger", "", "right", 1.0),
          ("place", "burger", "box", "right", 1.0), ("close", "box", "", "right", 1.0)]
    takes = [_take(f"a{i}", [(a, it, tg, h, d + 0.1 * i) for a, it, tg, h, d in w1]) for i in range(3)]
    takes.append(_take("a_mirror", [(a, it, tg, "left", d) for a, it, tg, h, d in w1]))
    for i in range(2):
        s = [Step("open", "box", "", "left", 0, 1), Step("hold", "box", "", "left", 1, 3),
             Step("pick", "burger", "", "right", 1, 2), Step("place", "burger", "box", "right", 2, 3 + 0.2 * i),
             Step("close", "box", "", "left", 3.5, 4.5)]
        takes.append(Take(s, f"b{i}"))
    takes.append(_take("fail", [("pick", "burger", "", "right", 1.0)], success=False))
    return takes


def test_takes_group_into_ways_never_averaged():
    m = merge(_burger_takes())
    assert m.skipped == ["fail"] and m.items == ["box", "burger"]
    assert [len(v.takes) for v in m.variants] == [4, 2]          # the mirrored take is the same way
    assert m.variants[0].ranges["total_s"] == (4.0, 4.8)          # what varies inside a way: a range
    inv = m.invariants
    assert [["open", "box", ""], ["put", "burger", "box"]] in inv["before"]
    assert [["put", "burger", "box"], ["close", "box", ""]] in inv["before"]
    assert inv["ends_on"] == {"burger": "box"} and ["put", "burger", "box"] in inv["must_place"]


def test_invariants_catch_a_wrong_plan():
    inv = merge(_burger_takes()).invariants
    ok = _take("p", [("open", "box", "", "right", 1), ("pick", "burger", "", "right", 1),
                     ("place", "burger", "box", "right", 1), ("close", "box", "", "right", 1)])
    assert satisfies(ok, inv) == []
    late = _take("p", [("open", "box", "", "right", 1), ("close", "box", "", "right", 1),
                       ("pick", "burger", "", "right", 1), ("place", "burger", "box", "right", 1)])
    assert any("before" in b for b in satisfies(late, inv))
    dropped = _take("p", [("open", "box", "", "right", 1), ("pick", "burger", "", "right", 1),
                          ("drop", "burger", "box", "right", 1), ("close", "box", "", "right", 1)])
    assert any("placed, not dropped" in b for b in satisfies(dropped, inv))


def test_place_or_drop_is_a_way_when_takes_differ():
    pl = [("pick", "can", "", "right", 1), ("place", "can", "bin", "right", 1)]
    dr = [("pick", "can", "", "right", 1), ("drop", "can", "bin", "right", 1)]
    m = merge([_take("p0", pl, persona="rookie"), _take("p1", pl), _take("d0", dr, persona="hothead")])
    assert len(m.variants) == 2 and m.invariants["must_place"] == [] and m.invariants["ends_on"] == {"can": "bin"}
    assert m.variants[1].personas == ["hothead"]
    first = choose(m)
    assert first[0].takes == ["p0", "p1"]
    after_fail = choose(m, failed=[first[0].signature])
    assert after_fail[0].takes == ["d0"]
    assert choose(m, fits=lambda v: "drop" not in v.signature[2])[0].takes == ["p0", "p1"]


def test_two_hands_onto_two_arms():
    b = [t for t in _burger_takes() if t.name == "b0"][0]
    # the box is on the robot's right, the burger on its left: mirror the person (who held the box left)
    arms = map_arms(b.steps, {"box": "right", "burger": "left"})
    assert arms == ["right", "right", "left", "left", "right"]
    # same sides as the person: keep it
    assert map_arms(b.steps, {"box": "left", "burger": "right"}) == ["left", "left", "right", "right", "left"]
    # one-handed take: each item to the arm on its side, kept until put down
    one = _take("o", [("pick", "cup", "", "right", 1), ("place", "cup", "tray", "right", 1),
                      ("pick", "lid", "", "right", 1), ("place", "lid", "cup", "right", 1)])
    assert map_arms(one.steps, {"cup": "left", "lid": "right"}) == ["left", "left", "right", "right"]
    # an arm holding one item doesn't pick a second: the other arm does
    two = _take("t", [("pick", "cup", "", "right", 1), ("pick", "lid", "", "right", 1),
                      ("place", "lid", "cup", "right", 1), ("place", "cup", "tray", "right", 1)])
    assert map_arms(two.steps, {"cup": "right", "lid": "right"}) == ["right", "left", "left", "right"]


def test_clamshell_box_opens_and_closes_in_the_twin():
    """Demo 2's burger box as an articulated item: it settles closed, a lid opened past upright stays
    open, a lid just opened falls shut, and perception still sees the closed box's extents."""
    import math

    import pytest

    pytest.importorskip("mujoco")
    import mujoco

    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.sim.articulated import is_closed, lid_angle, set_lid
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.vid2sim.twin import demo_start, mesh_table

    r = SimRobot(scene=mesh_table("clamshell_burger", "burger box", yaw=0.3), start_joints=demo_start(), sensor_noise=False)
    m, d, name = r.m, r.d, "burger_box_0"

    def settle(s=2.0):
        for _ in range(int(s / m.opt.timestep)):
            mujoco.mj_step(m, d)

    settle()
    assert is_closed(m, d, name) and d.xmat[m.body(name).id].reshape(3, 3)[2, 2] > 0.99
    set_lid(m, d, name, math.radians(100))              # past upright: falls open, lies on the table
    settle()
    assert lid_angle(m, d, name) > math.radians(175) and d.xmat[m.body(name).id].reshape(3, 3)[2, 2] > 0.99
    set_lid(m, d, name, math.radians(30))
    settle()
    assert is_closed(m, d, name)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    box = next(o for o in sk.perceive("table") if o.object_id == name)
    assert box.extents == pytest.approx([0.125, 0.125, 0.075], abs=1e-6)


def test_video_model_label_becomes_a_take():
    from roplay.vid2sim.tasks import take_from_vlm

    t = take_from_vlm({"clips": ["c1"], "success": True, "steps": [
        {"action": "pick", "item": "Red Can", "hand": "left", "start_s": 1, "end_s": 2},
        {"action": "Slide", "item": "red can", "target": "shelf", "hand": "?", "start_s": 2, "end_s": 3}]})
    assert [(s.action, s.hand) for s in t.steps] == [("pick", "left"), ("other", "right")] and t.name == "c1"
    assert merge([t]).items == ["red can"]
