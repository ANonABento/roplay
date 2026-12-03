"""A3: every grip is logged; a grip that missed isn't tried again; grips that keep failing on a kind
are skipped; a pick can be held to one exact grip (the rehearsed one)."""

from pathlib import Path

from roplay.motion.grip_log import BAD_MIN_TRIES, GripLog, grip_key

SCENE = Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml"


def test_grip_key_drops_arm_and_roll():
    assert grip_key("r:side10@+35~") == grip_key("l:side10@+35") == "side10@+35"


def test_stats_and_bad_grips(tmp_path):
    path = tmp_path / "grips.jsonl"
    g = GripLog(path, source="robot")
    for _ in range(BAD_MIN_TRIES):
        g.add(item="can_0", kind="can", grip="r:side25", result="slipped")
    g.add(item="can_0", kind="can", grip="r:side10~", result="held")
    g.add(item="can_0", kind="can", grip="r:side10", result="no_reach")  # fingers never closed: not counted
    GripLog(source="twin").add(kind="can", grip="r:side0", result="missed")  # another source: not mixed
    again = GripLog(path, source="robot")  # read back from the file
    assert again.stats("can") == {("can", "side25"): (0, BAD_MIN_TRIES), ("can", "side10"): (1, 1)}
    assert again.bad("can") == {"side25"} and again.bad("sock roll") == set()
    assert GripLog(path, source="twin").stats() == {}


def _twin():
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    r = SimRobot(scene=to_scene(load(SCENE)), start_joints=_snapshot_joints(SNAPSHOT), sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    sk.at = "table"
    _, objs = sk.look("table")
    return sk, next(o for o in objs if o.object_id == "can_0")


def test_after_a_miss_the_next_pick_uses_a_different_grip():
    sk, can = _twin()
    r1 = sk.pick(can)
    assert r1.status == "done", r1.say
    g1 = r1.data["grip"]
    assert sk.grip_log.records[-1]["result"] == "held" and sk.grip_log.records[-1]["grip"] == g1
    sk2, can2 = _twin()
    sk2.missed["can_0"] = {grip_key(g1)}  # say that grip had missed it
    r2 = sk2.pick(can2)
    assert r2.data.get("avoided") == [grip_key(g1)]
    assert r2.status == "done" and grip_key(r2.data["grip"]) != grip_key(g1), (r2.say, r2.data)


def test_only_grip_holds_the_pick_to_that_grip():
    sk, can = _twin()
    sk.only_grip = "r:no_such_grip"
    r = sk.pick(can)
    assert r.status == "failed" and r.stage == "plan" and "isn't available" in r.say, r.say
    assert sk.only_grip is None  # used once


def test_planner_only_offers_grips_the_reach_gets_to():
    """With the side grips ruled out, the planner used to offer topa, whose fast reach slides onto
    another arm shape and ends 182 mm off; the reach is now dry-run at planning time, and the grab
    reaches in joint space straight onto the planned arm shape (around what's in the way if need be)."""
    sk, can = _twin()
    sk.missed["can_0"] = {"side10@+35", "side25@+35"}
    r = sk.pick(can)
    assert r.stage != "grasp", r.say  # never "couldn't reach the grasp point" after a passing plan
    if r.data.get("tcp_err_m"):
        assert r.data["tcp_err_m"].get("reach", 0.0) == 0.0 and r.data["tcp_err_m"]["grasp"] < 0.006
