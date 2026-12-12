"""The eyes in the loop (docs/vision_plan.md): every look saved as data, and the whole chain in the twin
(look -> eyes -> find -> rehearse) graded against the twin's truth.
"""

import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes.objects import SeenObject, find, look_objects, mark_occlusions  # noqa: E402
from roplay.perception.eyes.record import add_result, load_look, save_look  # noqa: E402
from roplay.perception.eyes.scene import build_scene  # noqa: E402
from roplay.perception.eyes.twin import TwinSegmenter, demo_tabletop, look_pose, trial, twin_look  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "robot"


def test_saved_look_replays_and_keeps_its_result(tmp_path):
    meas = demo_tabletop(3)
    r, frames = twin_look(meas, look_pose(), 3)
    view = build_scene(frames)
    seg = TwinSegmenter(r, meas)
    ov = look_objects(view, seg)
    hits = find(ov, seg, "the white bottle")
    d = save_look(ov, tmp_path, tag="t", phrase="the white bottle", hits=hits, chosen=hits[0].oid, meta={"seed": 3})
    add_result(d, rehearsal={"ok": True})
    add_result(d, real={"ok": False, "why": "slipped"})  # merged, not replaced
    f2, look = load_look(d)
    assert look["phrase"] == "the white bottle" and look["chosen"] == hits[0].oid
    assert look["result"]["rehearsal"]["ok"] and look["result"]["real"]["why"] == "slipped"
    assert {o["oid"] for o in look["objects"]} == {o.oid for o in ov.objects}
    assert set(look["masks"]) == {o.oid for o in ov.objects} | {o["oid"] for o in look["scenery"]}  # scenery too
    for o in ov.objects:
        assert (look["masks"][o.oid] == o.mask).all()
    # the saved frames give the same scene back
    v2 = build_scene(f2)
    assert v2.work_surface.height == pytest.approx(view.work_surface.height, abs=1e-3)
    assert v2.work_surface.near_x == pytest.approx(view.work_surface.near_x, abs=2e-3)
    assert len(v2.regions) == len(view.regions)


def test_look_pose_sees_the_tables_near_edge():
    for seed in range(4):
        meas = demo_tabletop(seed)
        _, frames = twin_look(meas, look_pose(), seed)
        s = build_scene(frames).work_surface
        assert s.near_edge_seen, seed
        assert s.near_x == pytest.approx(meas.table.near_x, abs=0.005)


def test_partly_hidden_object_is_flagged():
    eye = np.array([0.3, 0.0, 1.47])

    def o(oid, x, y, cols):
        m = np.zeros((40, 60), bool)
        m[10:30, cols[0]:cols[1]] = True
        return SeenObject(oid, np.zeros((1, 3)), m, [], "cylinder", (x, y, 0.85, 0), (0.06, 0.06, 0.12), 0, 1, 0.78)

    near, far, beside = o("near", 0.72, -0.14, (20, 32)), o("far", 0.86, -0.13, (31, 40)), o("beside", 0.72, 0.1, (45, 55))
    mark_occlusions([near, far, beside], eye)
    assert far.occluded_by == ["near"] and near.occluded_by == [] and beside.occluded_by == []


def test_twin_end_to_end_on_the_arms_live2_scene():
    """The arm session's live2 scene as the twin's truth: the eyes find "the red can", the rehearsal on
    what they measured passes, and the arm working from their numbers puts the can in the bin."""
    from roplay.sim.tabletop import load

    t = trial(0, meas=load(DATA / "a1" / "live2" / "scene.yaml"), tag="live2")
    assert t.chosen_is_target and not t.ask and t.bin_seen
    assert t.pos_err < 0.006
    assert t.truth["ok"] and t.belief["ok"] and t.real["ok"], (t.truth, t.belief, t.real)
    # the twin's rendered depth loses more of a can's edge than the real head camera: it read the can 5.1 mm narrow
    # with the old one-pixel give-back, 8.1 mm with none (12-12, eyes_fit_1212.md: on the real 12-11 looks the can now
    # reads its own 66 mm, median)
    assert math.isfinite(t.size_err[0]) and abs(t.size_err[0]) < 0.009


def test_set_of_marks_answers_map_to_objects():
    """The VLM answers in numbers on the marked image; they map back to objects (no model: a stub)."""
    from roplay.perception.eyes.vlm import candidates, choose, describe

    meas = demo_tabletop(6)  # 4 items
    r, frames = twin_look(meas, look_pose(), 6)
    ov = look_objects(build_scene(frames), TwinSegmenter(r, meas))
    objs = candidates(ov)
    assert len(objs) >= 2

    class Stub:
        def __init__(self, text):
            self.text = text

        def ask(self, image, prompt, max_tokens=300):
            assert max(image.size) == 1280 and f"1 to {len(objs)}" in prompt
            return self.text

    assert [h.oid for h in choose(ov, Stub('Sure. {"ids": [2], "why": "the cup"}'), "the cup")] == [objs[1].oid]
    assert [h.oid for h in choose(ov, Stub('{"ids": [1, 2], "why": "both cans"}'), "the can")] == [objs[0].oid, objs[1].oid]
    assert choose(ov, Stub('{"ids": [], "why": "no banana"}'), "the banana") == []
    assert choose(ov, Stub('{"ids": [99]}'), "x") == []  # a number not on the image: ignored
    assert choose(ov, Stub("I think it's the red one"), "x") == []  # no JSON: no answer, never a guess
    d = describe(ov, Stub('{"objects": [{"id": 1, "name": "red soda can", "mass_g": 15, "rigid": true}]}'))
    assert d[objs[0].oid]["name"] == "red soda can" and objs[0].about["mass_g"] == 15
    # find hands relations to the VLM
    assert [h.oid for h in find(ov, ProjectionSegmenterStub(), "the one left of the cup",
                                vlm=Stub('{"ids": [1], "why": "left of it"}'))] == [objs[0].oid]


class ProjectionSegmenterStub:
    def text(self, enc, phrase, threshold=0.3):
        return []
