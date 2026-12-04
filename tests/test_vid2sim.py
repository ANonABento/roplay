"""Track B, V1 / V2: the video-draft contract, the draft maker, and a draft running in the twin."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from roplay.skills import load_library, load_skill
from roplay.storage.schemas import SkillPackage
from roplay.vid2sim.contract import check_draft, is_video_draft, surface_distance

REPO = Path(__file__).resolve().parents[1]
DRAFT = REPO / "configs" / "skill_drafts" / "pick_can_handmade_video.json"


def test_handwritten_packages_load_and_are_not_drafts():
    lib = load_library()
    assert len(lib) == 8
    assert not any(is_video_draft(s) for s in lib.values())


def test_video_style_draft_meets_the_contract():
    d = load_skill(DRAFT)
    assert is_video_draft(d) and check_draft(d) == []
    assert d.verified_embodiments == {}  # a draft knows nothing about a robot


def test_contract_catches_what_video_gets_wrong():
    d = json.loads(DRAFT.read_text())
    d["keypoints"][0]["pos_obj_frame"] = [0.0, 0.06, 0.07]  # 27 mm out from a 33 mm can
    d["verified_embodiments"] = {"agibot_g2_omnipicker": {"source": "vid2sim", "pre_grasp_pose_obj_frame": [0] * 6 + [1]}}
    d["stages"][2]["constraints"] = []
    bad = check_draft(SkillPackage.model_validate(d))
    assert any("off the object's surface" in b for b in bad)
    assert any("verified_embodiments" in b for b in bad)
    assert any("lift needs a follow" in b for b in bad)


def test_surface_distance_on_a_cylinder():
    s = load_skill(DRAFT)
    assert surface_distance(s, (0.033, 0.0, 0.06)) == pytest.approx(0.0, abs=1e-9)
    assert surface_distance(s, (0.0, 0.0, 0.06)) == pytest.approx(0.033)  # the axis: 33 mm in from the side
    assert surface_distance(s, (0.0, 0.0, 0.132)) == pytest.approx(0.010)  # 1 cm over the lid


def _synthetic_clip(handle: bool):
    """A round item (r 45 mm, 9 cm tall) seen from one side, a hand coming in along -x and
    pinching it, then the item lifted 10 cm."""
    from roplay.vid2sim.extract import Clip

    rng = np.random.default_rng(0)
    th = rng.uniform(-math.pi / 2, math.pi / 2, 3000)
    pts = [np.c_[0.045 * np.cos(th), 0.045 * np.sin(th), rng.uniform(0, 0.09, 3000)]]
    if handle:
        t = rng.uniform(0, 1, 300)
        pts.append(np.c_[0.045 + 0.025 * np.sin(t * math.pi), rng.normal(0, 0.004, 300), 0.02 + 0.05 * t])
    obj = np.vstack(pts) + rng.normal(0, 0.0015, (sum(len(p) for p in pts), 3))
    T = 50
    hand = np.full((T, 21, 3), np.nan)
    for t in range(T):
        a = min(1.0, t / 20)
        g = np.array([0.045 + 0.15 * (1 - a), 0.0, 0.05]) if not handle else np.array([0.06 + 0.15 * (1 - a), 0.0, 0.045])
        lift = np.array([0, 0, 0.004 * max(0, t - 29)])
        j = np.zeros((21, 3)) + g + [0.07, 0, 0]
        j[4] = g + [0, 0.012 if handle else 0.03, 0] + lift  # thumb on one side
        j[8] = j[12] = g + [0, -0.012 if handle else -0.03, 0] + lift  # index + middle on the other
        j[16] = j[20] = g + [0.03, -0.02, 0] + lift
        j[0] = g + [0.09, 0, 0.01] + lift
        j[5], j[9], j[13], j[17] = (g + [0.05, dy, 0.01] + lift for dy in (0.02, 0.0, -0.01, -0.02))
        hand[t] = j
    objs = [obj + [0, 0, 0.004 * max(0, t - 29)] for t in range(T)]
    table = np.c_[rng.uniform(-0.3, 0.3, (4000, 2)), np.zeros(4000)]
    return Clip(label="mug" if handle else "can", fps=30.0, hand=hand, obj_pts=objs, table_pts=table,
                video_uri="synthetic://test")


@pytest.mark.parametrize("handle", [False, True])
def test_draft_from_tracks(handle):
    from roplay.vid2sim.extract import make_draft

    dr = make_draft(_synthetic_clip(handle))
    s = dr.skill
    assert check_draft(s) == [], check_draft(s)
    oa = s.object_abstraction
    if handle:  # a part sticks out: no symmetry, x points at it, the contacts are on it
        assert oa.primitive_type == "mesh" and oa.symmetry == "none"
        assert all("handle" in s.keypoint(k).desc for k in ("contact_thumb", "contact_finger"))
    else:
        assert oa.primitive_type == "cylinder" and oa.dimensions_m["radius"] == pytest.approx(0.045, abs=0.003)
        assert oa.symmetry == "rot_z"
    lift = s.stages[2].constraints[0].path[-1].pos
    assert lift[2] == pytest.approx(0.08, abs=0.03)  # the item went up ~8-10 cm after the grasp


def test_handmade_draft_picks_a_can_in_the_twin():
    """The draft alone (no hand-written pick packages) picks a can off demo 1's table and drops
    it in the bin, touching nothing else."""
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.vid2sim.twin import demo_start, one_item_table, rehearse_with

    d = load_skill(DRAFT)
    # (x 0.65: at 0.695 the can is at the right hand's edge, where cedc0ff's 23 mm planner gap leaves no
    # side grip -- the IK stops 4-12 mm short of the waypoints; 0.60-0.66 and y -0.12..-0.20 all pick)
    out = rehearse_with(one_item_table("can", "cylinder", [0.033, 0.122], x=0.65, y=-0.114), "can_0",
                        {d.skill_id: d}, start_joints=demo_start())
    assert out["ok"], out.get("why")
    assert out["skill"] == d.skill_id and out["grip"].startswith("r:video_side")


DEXYCB = REPO / "configs" / "skill_drafts" / "dexycb"


@pytest.mark.parametrize("name", ["pick_soup_can_video_gthand", "pick_soup_can_video_perception", "pick_mug_video_perception"])
def test_dexycb_drafts_meet_the_contract(name):
    """Drafts made by scripts/vid2sim/dexycb_draft.py from DexYCB clips (picked by QA score, no ground truth)."""
    s = load_skill(DEXYCB / f"{name}.json")
    assert check_draft(s) == []
    assert s.source_metadata.video_uri.startswith("dexycb://")
    assert {"contact_thumb", "contact_finger", "pad_a", "pad_b"} <= {k.name for k in s.keypoints}


def test_mug_draft_grips_across_the_body_away_from_the_handle():
    """The mug draft (the person pinched the body near the rim, across it, not the handle) found the
    handle (x) and keeps the gripper's closing line square to it whatever way the mug is turned."""
    pytest.importorskip("mujoco")
    from roplay.motion.skill_grips import skill_grip_options

    s = load_skill(DEXYCB / "pick_mug_video_perception.json")
    oa = s.object_abstraction
    assert oa.primitive_type == "mesh" and oa.symmetry == "none"
    ext = (oa.dimensions_m["x"], oa.dimensions_m["y"], oa.dimensions_m["z"])
    for yaw in (0.0, math.pi):  # handle pointing away from / towards the robot
        opts = skill_grip_options(s, np.array([0.65, -0.15, 0.80]), ext, yaw)
        assert opts
        handle = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        assert all(abs(float(o.finger @ handle)) < math.sin(math.radians(15)) for o in opts)


def test_mesh_item_stands_in_the_twin():
    """A YCB mug (convex parts from its mesh) on demo 1's table: it settles upright, collides with its
    real shape (24 parts) and perception reports its bounding box."""
    pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.sim.mesh_items import size
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.vid2sim.twin import demo_start, mesh_table

    r = SimRobot(scene=mesh_table("ycb_mug", "mug", yaw=0.7), start_joints=demo_start(), sensor_noise=False)
    b = r.m.body("mug_0").id
    assert r.d.xmat[b].reshape(3, 3)[2, 2] > 0.99
    assert sum(r.m.geom_bodyid == b) == 24
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    mug = next(o for o in sk.perceive("table") if o.object_id == "mug_0")
    assert mug.extents == pytest.approx(size("ycb_mug"), abs=1e-6)


def test_regress_statistics_and_gate():
    from roplay.vid2sim import regress

    lo, hi = regress.wilson(7, 10)
    assert 0.39 < lo < 0.40 and 0.89 < hi < 0.90
    assert regress.mcnemar_p(0, 6) == pytest.approx(2 / 64)
    old = {(0, "a"): {"ok": True}, (1, "a"): {"ok": False}, (2, "a"): {"ok": False}}
    better = {(0, "a"): {"ok": True}, (1, "a"): {"ok": True}, (2, "a"): {"ok": False}}
    swapped = {(0, "a"): {"ok": False}, (1, "a"): {"ok": True}, (2, "a"): {"ok": True}}
    assert regress.not_worse(better, old)
    assert not regress.not_worse(swapped, old)  # more pass, but one that passed now fails
    assert regress.not_worse(swapped, old, allow=1)


def test_search_edits_and_breaks_change_only_what_they_say():
    from roplay.vid2sim.search import break_package, candidates, move_contacts

    s = load_library()["pick_soda_cup"]
    out = move_contacts(s, d_out=0.02)
    a0, a1 = np.array(s.keypoint("side_a").pos_obj_frame), np.array(out.keypoint("side_a").pos_obj_frame)
    assert np.linalg.norm(a1[:2]) == pytest.approx(np.linalg.norm(a0[:2]) + 0.02) and a1[2] == pytest.approx(a0[2])
    assert break_package(s, "wrong_size").object_abstraction.dimensions_m["radius"] == pytest.approx(0.044 * 1.35, abs=1e-4)
    names = [n for n, _ in candidates(s)]
    assert "contacts_out-0.02" in names and len(names) == len(set(names))


def test_proposer_edits_are_checked_and_structural():
    from roplay.vid2sim.proposer import apply_edits

    s = load_skill(DEXYCB / "pick_mug_video_perception.json")
    out = apply_edits(s, [{"op": "add_grasp", "args": {"name": "above", "contacts": ["pad_a", "pad_b"], "approach": [0, 0, -2]}},
                          {"op": "turn_pads", "args": {"from": ["pad_a", "pad_b"], "deg": 90, "names": ["qa", "qb"]}}])
    assert [g.name for g in out.grasps][-1] == "above" and out.grasps[-1].approach_obj_frame == (0.0, 0.0, -1.0)
    a, qa = np.array(s.keypoint("pad_a").pos_obj_frame), np.array(out.keypoint("qa").pos_obj_frame)
    c = np.array([s.object_abstraction.dimensions_m["body_dx"], 0.0])
    assert np.linalg.norm(qa[:2] - c) == pytest.approx(np.linalg.norm(a[:2] - c), abs=1e-3) and qa[2] == a[2]
    with pytest.raises(ValueError):
        apply_edits(s, [{"op": "teleport", "args": {}}])
    with pytest.raises((ValueError, KeyError)):
        apply_edits(s, [{"op": "add_grasp", "args": {"name": "x", "contacts": ["nope", "pad_b"], "approach": [1, 0, 0]}}])


def test_cli_proposer_parses_the_headless_reply(monkeypatch):
    import subprocess

    from roplay.vid2sim.proposer import CLIProposer

    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["cwd"] = cmd, kw["cwd"]
        out = {"structured_output": {"reason": "lower the drop", "edits": [
                   {"op": "set_on_offset", "package": "drop", "args_json": "{\"stage\": \"place\", \"z_m\": 0.05}"},
                   {"op": "move_keypoint", "args_json": "not json"}]},
               "usage": {"output_tokens": 12}, "total_cost_usd": 0.05, "duration_ms": 900, "num_turns": 1}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    s = load_skill(DEXYCB / "pick_mug_video_perception.json")
    prop = CLIProposer(max_calls=1, drop=load_library()["drop_in_bin"])
    p, = prop.propose(s, {}, [])
    assert seen["cmd"][:2] == ["claude", "-p"] and "--tools" in seen["cmd"] and "drop" in seen["cmd"][2]
    assert p["edits"] == [{"op": "set_on_offset", "args": {"stage": "place", "z_m": 0.05}, "package": "drop"}]
    assert p["cost_usd"] == 0.05 and p["tokens"] == {"output_tokens": 12}
    assert prop.propose(s, {}, []) == []          # the cap


def test_draft_on_the_items_own_mesh():
    """With the item's surface given, contacts land on it and the pads are its far sides along the
    pinch line, whatever its shape."""
    from roplay.vid2sim.extract import make_draft

    clip = _synthetic_clip(handle=False)
    th = np.linspace(0, 2 * math.pi, 400)
    z = np.linspace(0, 0.09, 30)
    clip.item_surface = np.array([[0.045 * math.cos(t), 0.045 * math.sin(t), zz] for t in th for zz in z])
    clip.mesh_uri = "synthetic://cylinder"
    dr = make_draft(clip)
    s = dr.skill
    assert check_draft(s) == [] and s.object_abstraction.primitive_type == "mesh"
    pa, pb = (np.array(s.keypoint(k).pos_obj_frame) for k in ("pad_a", "pad_b"))
    assert np.linalg.norm(pa - pb) == pytest.approx(0.09, abs=0.006)  # across the 9 cm body


def test_coarse_what_expands_into_gripper_grasps():
    """A Ray-Ban-style draft keeps only the part and the side; expand() makes pinch grasps whose pads
    are on the item, pass through a round body's axis, and come in from the voted side."""
    from roplay.vid2sim.coarse import coarse_from_draft, expand

    fine = load_skill(DEXYCB / "pick_soup_can_video_perception.json")
    c = coarse_from_draft(fine)
    assert check_draft(c) == [] and [g.contacts for g in c.grasps] == [["part_centre"]]
    e = expand(c)
    assert check_draft(e) == [] and len(e.grasps) == 5
    r = e.object_abstraction.dimensions_m["radius"]
    h0 = np.array(c.grasps[0].approach_obj_frame[:2])
    for g in e.grasps:
        a, b = (np.array(e.keypoint(k).pos_obj_frame) for k in g.contacts)
        assert np.linalg.norm(a[:2]) == pytest.approx(r, abs=1e-3) and np.linalg.norm(b[:2]) == pytest.approx(r, abs=1e-3)
        assert np.linalg.norm((a + b)[:2] / 2) < 1e-3  # through the axis
        assert np.dot(np.array(g.approach_obj_frame[:2]), h0) > 0  # from the voted side


def test_what_compares_where_on_the_item_not_where_in_the_room():
    from roplay.vid2sim import what as W

    up = np.array([0.0, 0.0, 1.0])
    person = {"centre": np.array([0.05, 0.0, 0.10]), "approach": np.array([-1.0, 0, 0]), "line": np.array([0, 1.0, 0]),
              "up": up, "item": np.array([0.0, 0.0, 0.08])}
    # the draft saw the item 20 cm away but took the same spot on it, from the same side, same pinch line
    draft = {"centre": np.array([0.25, 0.0, 0.10]), "approach": np.array([-0.9, 0.1, 0]), "line": np.array([0, -1.0, 0]),
             "up": up, "item": np.array([0.20, 0.0, 0.08])}
    c = W.compare(draft, person)
    assert c["part_ok"] and c["part_m"] < 1e-9 and c["approach_ok"] and c["line_ok"]
    v = W.vote([{"centre": np.zeros(3), "approach": np.array([1.0, 0, 0]), "line": np.array([0, 1.0, 0])}] * 2
               + [{"centre": np.ones(3), "approach": np.array([-1.0, 0, 0]), "line": np.array([1.0, 0, 0])}])
    assert np.allclose(v["approach"], [1, 0, 0]) and np.allclose(v["centre"], 0)
