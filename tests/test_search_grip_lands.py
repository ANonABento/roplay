"""Plan == execution for the grasp search: every grip the search approves gets the hand to the grasp point when the
sim pick runs it (within the grasp tolerance: never "couldn't reach the grasp point" after a passing plan).

The bug this pins (12-08, test_grip_log since the search merged): from the A4 snapshot pose the right wrist rests
12 mm from the demo table's can. `grab.open_here` judged the whole arm's gap, so the fingers stayed shut through the
reach the planner had checked with them open; shut, the linkage's fingertips reach further forward, the reach
knocked the can over and the grasp line then missed by 93 mm."""

from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC, OUT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (G2_SRC.exists() or (OUT_DIR / "g2.xml").exists()), reason="no twin model")

SCENE = Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml"


def _twin():
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene

    r = SimRobot(scene=to_scene(load(SCENE)), start_joints=_snapshot_joints(SNAPSHOT), sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    sk.at = "table"
    _, objs = sk.look("table")
    return r, sk, {o.object_id: o for o in objs}


def test_the_fingers_open_at_once_when_only_the_wrist_rests_near_something():
    from roplay.motion.grab import REACH_GAP, finger_geoms, open_here
    from roplay.motion.stance import set_gripper

    r, sk, _ = _twin()
    ik = sk.gp.iks["right"]
    ik.sync(r.d.qpos)
    assert ik.min_gap() < REACH_GAP  # the wrist rests by the can (the case: the fingers stayed shut)
    q = r.d.qpos.copy()
    set_gripper(ik.m, q, sk.P, sk.P.arms["right"].end_effector, 0.0975)
    ik.sync(q)
    assert ik.min_gap(only=finger_geoms(ik, sk.P, "right")) >= REACH_GAP  # ... the opened fingers are well clear
    assert open_here(sk.gp.iks, "right", r.d.qpos.copy(), sk.P, 0.0975, 0.0) is None  # so they open all the way now


@pytest.mark.parametrize("item,n", [("can_0", 3), ("sock_roll_0", 2)])
def test_every_grip_the_search_approves_lands_at_the_grasp_point(item, n):
    """The search's best grip, then (that one ruled out) its next best, and so on: each one the sim pick runs
    reaches the grasp point (the grasp error within GRASP_TOL, the measured landing too) -- whatever happens
    after the close (a slip is the hold's physics, not the reach's). A grip from the old families (the search's
    fall-back) must land too."""
    from roplay.motion.grip_log import grip_key
    from roplay.sim.skills import GRASP_TOL

    seen: set = set()
    approved = searched = 0
    for _ in range(n):
        _, sk, objs = _twin()
        sk.missed[item] = set(seen)
        res = sk.pick(objs[item], _again=False)  # (no second try: the first grip's own landing counts)
        if res.stage == "plan":
            break  # nothing more approved
        g = res.data["grip"]
        approved += 1
        searched += bool(res.data.get("search"))  # (the search's, or the old families' when stage 2 fell back)
        assert res.stage != "grasp", (g, res.say)
        err = res.data.get("tcp_err_m") or {}
        assert err.get("grasp", 1.0) <= GRASP_TOL, (g, err)
        assert err.get("reach", 0.0) == 0.0, (g, err)
        seen.add(grip_key(g))
    assert approved >= 1 and searched >= 1
