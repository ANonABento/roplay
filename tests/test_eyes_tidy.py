"""What matters on a look (eyes/tidy.py) and the look to the side (eyes/sweep.py).

- real looks from robot day 12-05 (data/robot/eyes/looks_1205: frames + the robot's own SAM 3 masks,
  replayed without a model): 14-17 objects per look become the cube and the bin, both where they were;
  bin rim pieces join the bin; a cube dropped in the bin stays a cube; clutter within reach stays an
  obstacle for the rehearsal;
- the twin: the head turns left and back, the side look's obstacles and view join the scene, and the
  unseen space shrinks; on the 12-05 left-arm case each extra view removes unseen space.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes.record import replay_look  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOOKS = ROOT / "data" / "robot" / "eyes" / "looks_1205"
LEFT = ROOT / "data" / "robot" / "a1" / "cube_left_1305"


def _recorded(look, oid):
    return next(o for o in look["objects"] if o["oid"] == oid)


# --- real looks ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("stamp", ["20261205_143820", "20261205_144618"])
def test_real_look_keeps_the_cube_and_the_bin_and_nothing_else_far(stamp):
    """12-05: 14 / 17 objects on a table holding a cube and a bin (clutter on the next tables, the
    cable, the wall's corner, bin rim pieces). After tidy: the cube and the bin where they were (1 cm),
    anything else left an item is on the work table within an arm's reach."""
    from roplay.perception.eyes.tidy import within_reach

    ov, look = replay_look(LOOKS / stamp)
    assert len(look["objects"]) >= 14
    ids = {o.oid for o in ov.objects}
    assert {look["chosen"], look["bin"]} <= ids
    for oid in (look["chosen"], look["bin"]):
        o, rec = ov.get(oid), _recorded(look, oid)
        assert math.hypot(o.pose[0] - rec["pose"][0], o.pose[1] - rec["pose"][1]) < 0.01, oid
    assert len(ov.objects) <= 4, [(o.oid, o.pose[:2]) for o in ov.objects]
    for o in ov.objects:
        if o.label != "bin":
            assert within_reach(np.asarray(o.pose[:3]), ov.scene.frames.joints), o.oid
    # every object rebuilt from the masks is accounted for: an item, scenery with a reason, or merged (a mask whose
    # points now lie within the plane's noise band -- a 1 cm flat thing at 2 m -- isn't rebuilt at all)
    rebuilt, _ = replay_look(LOOKS / stamp, tidy=False)
    assert len(rebuilt.objects) >= len(look["objects"]) - 2
    assert all(why for _, why in ov.scenery) and len(ov.scenery) + len(ov.objects) + len(ov.tidy_note["merged"]) \
        == len(rebuilt.objects)


def test_bin_rim_pieces_join_the_bin():
    """12:38: two slivers along the bin's rim (32 and 30 points, 1 cm thin) were objects of their own."""
    ov, look = replay_look(LOOKS / "20261205_143820")
    merged = dict(ov.tidy_note["merged"])
    assert merged.get("obj_8") == look["bin"] and merged.get("obj_10") == look["bin"], merged
    b = ov.bin
    assert b.extents == pytest.approx(_recorded(look, look["bin"])["extents"], abs=1e-3)  # the drop target as found


def test_a_cube_in_the_bin_stays_a_cube():
    """12:39: the cube lay in the bin (the bin wasn't labelled that look): 85 points over the rim, touching
    the bin everywhere -- a thing of its own, not a piece of the bin."""
    ov, look = replay_look(LOOKS / "20261205_123907")
    assert look["chosen"] not in dict(ov.tidy_note["merged"])
    assert look["chosen"] in {o.oid for o in ov.objects} | {o.oid for o, _ in ov.scenery}


def test_marks_on_the_parked_gripper_are_the_robot_not_items_or_obstacles():
    """16:58: two masks on the parked right gripper / wrist (no depth points left after the self-filter, so
    placed flat 'on the table' beside the cube: obj_10 4x2.5 cm, obj_11 3.7x2x8 cm) were items. The depth
    under them lies on the robot model at the look: the robot's own. The cube next to them stays an item,
    and no obstacle sits by the gripper."""
    from roplay.perception.eyes.objects import to_tabletop

    ov, look = replay_look(LOOKS / "20261205_165715")
    why = dict((o.oid, w) for o, w in ov.scenery)
    assert why.get("obj_10") == why.get("obj_11") == "the robot's own", why
    ids = {o.oid for o in ov.objects}
    assert {"obj_3", look["bin"]} <= ids and not ids & {"obj_10", "obj_11"}
    cube = ov.get("obj_3")
    rec = _recorded(look, "obj_3")
    assert math.hypot(cube.pose[0] - rec["pose"][0], cube.pose[1] - rec["pose"][1]) < 0.01
    meas = to_tabletop(ov)
    for oid in ("obj_10", "obj_11"):
        x, y = _recorded(look, oid)["pose"][:2]
        assert not [b for b in meas.obstacles if abs(b.x - x) < b.size[0] / 2 + 0.02 and abs(b.y - y) < b.size[1] / 2 + 0.02
                    and b.z - b.size[2] / 2 < meas.table.height + 0.1], oid


def test_clutter_within_reach_stays_an_obstacle():
    """What tidy sets aside is no item, but within the obstacle reach the rehearsal still sees it."""
    from roplay.perception.eyes.objects import to_tabletop
    from roplay.perception.eyes.obstacles import REACH_M

    ov, look = replay_look(LOOKS / "20261205_143820")
    meas = to_tabletop(ov)
    assert {i.name for i in meas.items} <= {o.oid for o in ov.objects}
    near = [o for o, _ in ov.scenery if math.hypot(*o.pose[:2]) < REACH_M - 0.1 and len(o.points) > 200]
    # the one thing set aside within reach here was a can at (0.87, 0.71) on the table: the old table rule
    # (floor read under the plane where it lay, not where its ray crossed) cut the table at x 0.74 and
    # left it off. Since the 12-08 fix it is an item; what is left aside within reach must still be covered
    assert near or any(math.hypot(o.pose[0] - 0.87, o.pose[1] - 0.71) < 0.05 for o in ov.objects)
    for o in near:
        P = o.points[np.hypot(o.points[:, 0], o.points[:, 1]) < REACH_M - 0.05]

        def covered(p):
            return any(abs(p[0] - b.x) <= b.size[0] / 2 + 0.03 and abs(p[1] - b.y) <= b.size[1] / 2 + 0.03 and
                       abs(p[2] - b.z) <= b.size[2] / 2 + 0.03 for b in meas.obstacles)

        assert np.mean([covered(p) for p in P[::10]]) > 0.8, o.oid


def test_find_never_offers_scenery():
    """A word for a thing on the next table finds nothing: the mask it gets is scenery, not an item."""
    from roplay.perception.eyes.objects import find
    from roplay.perception.eyes.segment import Mask

    ov, look = replay_look(LOOKS / "20261205_143820")
    far = next(o for o, why in ov.scenery if why in ("past the work table", "out of reach") and len(o.points) > 500)

    class Seg:
        def text(self, enc, phrase, threshold=0.3):
            return [Mask(far.mask.copy(), 0.9, (0, 0, 0, 0), phrase)]

    hits = find(ov, Seg(), "the green thing")
    assert not any(h.oid for h in hits)  # nothing to pick
    assert far.oid not in {o.oid for o in ov.objects}


def test_find_says_a_named_thing_on_the_table_is_out_of_reach():
    """Words for a thing set aside as out of reach: no pick, but a hit that names it and how far past reach it is
    (the voice says "I can see it, it's too far", not "I can't see it"). Past the table's edge stays nothing."""
    from roplay.perception.eyes.objects import find
    from roplay.perception.eyes.segment import Mask

    ov, look = replay_look(LOOKS / "20261205_143820")
    by_why = {}
    for o, why in ov.scenery:
        if o.mask is not None and o.mask.any():
            by_why.setdefault(why, o)

    def seg(o):
        class Seg:
            def text(self, enc, phrase, threshold=0.3):
                return [Mask(o.mask.copy(), 0.9, (0, 0, 0, 0), phrase)]
        return Seg()

    if "out of reach" in by_why:
        o = by_why["out of reach"]
        (h,) = find(ov, seg(o), "the green thing")
        assert h.oid == "" and h.far == o.oid and h.past_m > 0 and h.why.startswith("out of reach")
    if "past the work table" in by_why:
        assert find(ov, seg(by_why["past the work table"]), "the green thing") == []
    assert "out of reach" in by_why or "past the work table" in by_why


def test_the_vlm_fallback_sees_what_is_out_of_reach():
    """A name the text head doesn't know goes to the VLM over the numbered image: first what is within reach, and
    only when that is nothing, the things set aside as out of reach. A pick there is the too-far hit."""
    import json

    from roplay.perception.eyes.objects import find
    from roplay.perception.eyes.vlm import candidates, marked

    ov, look = replay_look(LOOKS / "20261205_143820")
    beyond = [o for o, why in ov.scenery if why == "out of reach" and o.mask is not None and o.mask.any()]
    far = marked(ov, beyond)[1][0]
    near = marked(ov, candidates(ov))[1][0]

    class Seg:
        def text(self, enc, phrase, threshold=0.3):
            return []

    def vlm(*answers):  # one answer per ask
        left = list(answers)

        class V:
            def ask(self, image, prompt, max_tokens=300):
                if "The person said" not in prompt:  # vlm.seen_names: what each is, asked without the phrase
                    return '{"seen": {}}'
                return json.dumps({"ids": left.pop(0), "why": "test"})
        return V()

    (h,) = find(ov, Seg(), "the mushroom", vlm=vlm([], [1]))
    assert h.oid == "" and h.far == far.oid and h.past_m > 0
    (h,) = find(ov, Seg(), "the mushroom", vlm=vlm([1]))  # within reach: the far things are never asked about
    assert h.oid == near.oid and not h.far
    assert find(ov, Seg(), "the mushroom", vlm=vlm([], [])) == []


# --- the look to the side -------------------------------------------------------------------------------
def test_side_look_in_the_twin_sees_a_post_beside_the_table_and_shrinks_unseen_space():
    """A post left of the table, out of the look ahead: the head turns left (and back), the side look's
    cloud puts the post in as seen obstacles, its view joins `views`, the unseen space shrinks."""
    from roplay.perception.eyes.objects import look_objects, to_tabletop
    from roplay.perception.eyes.scene import build_scene
    from roplay.perception.eyes.sweep import HEAD_YAW, look_around, twin_grab, unseen_report
    from roplay.perception.eyes.twin import TwinSegmenter, demo_tabletop, look_pose
    from roplay.sim.keepout import KeepOut, _sees
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BoxMeas, to_scene

    post = BoxMeas(name="post", x=0.45, y=0.80, z=0.95, size=(0.08, 0.08, 0.40))
    truth = demo_tabletop(3).model_copy(update={"obstacles": [post]})
    r = SimRobot(scene=to_scene(truth, 3), start_joints=look_pose(), sensor_noise=True)
    q0 = r.joint_positions([HEAD_YAW])[0]
    ahead = twin_grab(r, "ahead")
    side = look_around(r, yaws=(0.6,))
    assert r.joint_positions([HEAD_YAW])[0] == pytest.approx(q0, abs=0.01)  # the head is back
    assert side[0].joints[HEAD_YAW] == pytest.approx(0.6, abs=0.02)
    ov = look_objects(build_scene(ahead), TwinSegmenter(r, truth))
    one = to_tabletop(ov)
    two = to_tabletop(ov, side=[build_scene(f) for f in side])
    c = np.array([[post.x, post.y, post.z]])

    def on_post(m):
        return [b for b in m.obstacles if abs(b.x - post.x) < b.size[0] / 2 + 0.04 and abs(b.y - post.y) < b.size[1] / 2 + 0.04]

    assert not any(_sees(np.asarray(v.T), v.intrinsics, v.size, c)[0] for v in one.views) and not on_post(one)
    assert [v.source for v in two.views] == ["head", "head_yaw+0.60"] and two.obstacle_note["looks"] == 2
    assert on_post(two)  # seen from the side: in the twin as obstacles (a view is never added without them)
    rep = unseen_report(one, side_views=two.views[1:])["steps"]
    assert rep[1]["unseen_m3"] < rep[0]["unseen_m3"] - 0.3
    ko = KeepOut.from_meas(two, r.m)
    assert ko.clearance(np.array([[0.45, 0.65, 0.95]]))[0] > 0  # beside the post: seen now


def test_each_side_view_removes_unseen_space_on_the_left_arm_case():
    """12-05 left-arm cube (the mirror spot): the left reach swings the elbow out of the look ahead. Views
    by FK with the head turned (what `capture_view.py --sweep` would take) shrink the unseen space."""
    from roplay.perception.eyes.scene import _Robot
    from roplay.perception.eyes.sweep import side_joints, view_at
    from roplay.sim.keepout import KeepOut
    from roplay.sim.tabletop import load

    meas = load(LEFT / "scene_mirror_1446.yaml")
    look = dict(meas.views[0].joints)
    assert np.allclose(view_at(look).T, meas.views[0].T, atol=1e-4)  # FK view = the saved look's own
    m = _Robot.get().m
    unseen = [KeepOut.from_meas(meas, m).note["unseen_m3"]]
    views = list(meas.views)
    for y in (0.6, -0.6):
        views.append(view_at(side_joints(look, y)))
        unseen.append(KeepOut.from_meas(meas.model_copy(update={"views": views}), m).note["unseen_m3"])
    assert unseen[0] > unseen[1] > unseen[2], unseen
    assert unseen[0] - unseen[1] > 0.3


def test_position_words_leave_no_stray_noun():
    from roplay.perception.eyes.objects import _noun, _words

    assert _noun(_words("the item on the right")) == ("right", "")
    assert _noun(_words("the one on the left hand side")) == ("left", "")
    assert _noun(_words("the can on the right")) == ("right", "can")
    assert _noun(_words("the tallest one")) == ("tallest", "")
    assert _noun(_words("the red can")) == (None, "red can")
    assert _noun(_words("the cup of tea")) == (None, "cup of tea")  # no position word: the words stay as said
