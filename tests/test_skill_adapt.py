"""SkillPackage 1.2: keypoints + grasps + stages, retrieval by label, adapting to the live object,
and grip options that come from the package (so editing the package changes the grasp)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from roplay.skills import load_library
from roplay.skills.adapt import retrieve, scaled_keypoints
from roplay.storage.schemas import SkillPackage

REPO = Path(__file__).resolve().parents[1]
LIB = load_library()
PICKS = ("pick_soda_cup", "pick_burger_box", "pick_fry_carton")


def test_library_is_1_2_and_old_packages_still_load():
    assert all(s.schema_version == "1.2.0" for s in LIB.values())
    old = SkillPackage.model_validate(json.loads((REPO / "tests/fixtures/mock_soda_can_skill.json").read_text()))
    assert old.schema_version == "1.1.0" and old.keypoints == [] and old.grasps == []


def test_unknown_keypoint_is_rejected():
    d = LIB["pick_soda_cup"].model_dump()
    d["grasps"][0]["contacts"] = ["side_a", "nope"]
    with pytest.raises(ValidationError, match="unknown keypoints"):
        SkillPackage.model_validate(d)


def test_pick_pads_sit_on_the_faces_they_close_on():
    """The fingers close across y: both pads on the y faces, at the object's real half-size
    (the old fry-carton contacts were 2 cm inside a 9 cm box)."""
    for sid in PICKS:
        s = LIB[sid]
        oa = s.object_abstraction
        half = oa.dimensions_m.get("radius") or oa.dimensions_m["y"] / 2
        for g in s.grasps:
            a, b = (np.array(s.keypoint(n).pos_obj_frame) for n in g.contacts)
            assert a[1] == pytest.approx(half) and b[1] == pytest.approx(-half), (sid, g.name)
        assert [st.name for st in s.stages] == ["approach", "close", "lift"]
        assert s.stages[1].expect.holding


def test_retrieve_by_label():
    assert retrieve(LIB, "soda cup").skill_id == "pick_soda_cup"
    assert retrieve(LIB, "fry_carton").skill_id == "pick_fry_carton"
    assert retrieve(LIB, "fries").skill_id == "pick_fry_carton"
    assert retrieve(LIB, "cup").skill_id == "pick_soda_cup"
    assert retrieve(LIB, "milkshake machine") is None
    assert retrieve(LIB, "tray", verb="slide").skill_id.startswith("slide_tray_forward")


def test_keypoints_near_a_face_keep_their_distance_middle_ones_scale():
    s = LIB["pick_soda_cup"]  # source: 88 mm wide, 145 mm tall
    k = scaled_keypoints(s, (0.07, 0.07, 0.20))  # thinner, taller cup
    assert k["top_a"][2] == pytest.approx(0.20 - 0.03)  # still 3 cm below the top
    assert k["side_a"][2] == pytest.approx(0.10)  # middle height scales to the middle
    assert k["side_a"][1] == pytest.approx(0.035) and k["side_b"][1] == pytest.approx(-0.035)  # on the faces


def _opts(skill, ext, yaw=None, center=(0.7, -0.2, 0.75)):
    from roplay.motion.skill_grips import skill_grip_options

    return skill_grip_options(skill, np.array(center), ext, yaw)


def test_long_box_grips_close_across_the_short_side_from_the_ends():
    pytest.importorskip("mujoco")
    s = LIB["pick_fry_carton"]
    ext = (0.10, 0.045, 0.12)
    yaw = 0.3  # long axis turned 0.3 rad in base_link
    long_ax = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    opts = _opts(s, ext, yaw)
    assert opts
    for o in opts:
        assert o.width == pytest.approx(0.045)  # never across the 10 cm side
        assert abs(np.dot(o.finger, long_ax)) < 1e-6  # fingers open across the long axis
        if o.name.startswith("side"):
            a = o.waypoints[0].approach
            assert abs(np.dot(a[:2] / np.linalg.norm(a[:2]), long_ax[:2])) == pytest.approx(1.0)  # in from an end
            # holding the near end: grasp point 3 cm in from the end face nearest the robot
            g = o.waypoints[1].pos
            assert abs(np.dot(g - np.array([0.7, -0.2, 0.75]), long_ax)) == pytest.approx(0.05 - 0.03)


def test_editing_the_package_changes_the_grasp():
    """No code change: drop the top grasp and move the side pads up -> the options follow."""
    pytest.importorskip("mujoco")
    d = LIB["pick_soda_cup"].model_dump()
    d["grasps"] = [g for g in d["grasps"] if g["name"] != "top"]
    for kp in d["keypoints"]:
        if kp["name"].startswith("side"):
            kp["pos_obj_frame"] = (*kp["pos_obj_frame"][:2], 0.11)  # upper part of the cup
    edited = SkillPackage.model_validate(d)
    ext, c = (0.088, 0.088, 0.145), np.array([0.7, -0.2, 0.75])
    before, after = _opts(LIB["pick_soda_cup"], ext, center=c), _opts(edited, ext, center=c)
    assert any(o.name.startswith("top") for o in before)
    assert not any(o.name.startswith("top") for o in after)
    z_grasp = {round(o.waypoints[1].pos[2], 4) for o in after}
    assert z_grasp == {round(c[2] - 0.145 / 2 + 0.11, 4)}
