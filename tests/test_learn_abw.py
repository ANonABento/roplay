"""Track D helpers: AgiBot World instruction parsing, gripper width, pick-and-place cycles."""
import sys
from pathlib import Path

import numpy as np

from roplay.learn import abw, grip_stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "learn"))


def test_item_phrase_and_kind():
    cases = {
        "Right arm picks up the small empty Coke bottle on the table": ("small empty Coke bottle", "bottle"),
        "The right arm picks up the yellow boxed yogurt from the refrigerated display case.": ("yellow boxed yogurt", "box"),
        "left arm picked up the red canned goods": ("red canned goods", "can"),
        "Left arm picks up the paper ball on the table": ("paper ball", "ball"),
        "Right arm picks up the Coke paper cup on the table": ("Coke paper cup", "cup"),
    }
    for ins, (phrase, kind) in cases.items():
        assert abw.item_phrase(ins) == phrase
        assert abw.item_kind(phrase) == kind
    assert abw.arm_of("Left arm picks up the lunch box") == "left"


def test_subtask_wrappers_are_not_picks():
    assert not abw.is_pick({"track": "subtask", "skill": "Pick", "instruction": "Pickup."})
    assert abw.is_pick({"track": "default", "skill": "Pick(Pick up)", "instruction": "Right arm picks up the cup on the table"})


def test_width_and_close_frame():
    assert grip_stats.width_mm(0.0) == 120.0 and grip_stats.width_mm(-0.91) == 0.0
    cmd = np.array([0, 0, -0.2, -0.5, -0.9, -0.9])
    assert grip_stats.close_frame(cmd, 0, 6) == 3
    meas = np.array([0, -0.8, -0.8, -0.05, -0.8, -0.8])
    assert grip_stats.regrasps(meas, 0, 6) == 1


def test_cycles_pair_two_handed_picks():
    from abw_to_lerobot import pairs

    segs = [
        {"skill": "Pick(Pick up)", "instruction": "Left arm picks up the lunch box on the table", "start_frame_index": 38, "end_frame_index": 149},
        {"skill": "Pick(Pick up)", "instruction": "Right arm picks up the paper ball on the table", "start_frame_index": 149, "end_frame_index": 239},
        {"skill": "Rotate(Rotate)", "instruction": "Waist turns right to face the trash can", "start_frame_index": 239, "end_frame_index": 307},
        {"skill": "Place(Place)", "instruction": "Right arm puts the paper ball into the trash can", "start_frame_index": 307, "end_frame_index": 375},
        {"skill": "Place(Place)", "instruction": "Left arm puts the lunch box into the trash can", "start_frame_index": 375, "end_frame_index": 457},
    ]
    out = pairs({"instruction_segments": {"0": segs}})
    assert out == [(0, 38, 457, "Pick up the lunch box and the paper ball and put them into the trash can.", "left+right")]


def test_item_at_hand_finds_a_box_on_a_table():
    # synthetic: camera 1 m above a table at z=0.7 looking straight down, a 6x6x5 cm box under the hand
    K = np.array([[300.0, 0, 160], [0, 300.0, 100], [0, 0, 1]])
    cam = np.eye(4)
    cam[:3, :3] = np.diag([1.0, -1.0, -1.0])  # optical z points down
    cam[:3, 3] = [0.5, 0.0, 1.7]
    v, u = np.mgrid[0:200, 0:320]
    x, y = (u - 160) / 300.0, (v - 100) / 300.0  # rays (camera frame, per metre of depth)
    wx, wy = 0.5 + x * 1.0, -y * 1.0  # where each ray meets the table plane (1 m down)
    depth = np.full((200, 320), 1000.0)
    on_box = (np.abs(wx - 0.5) < 0.03) & (np.abs(wy) < 0.03)
    depth[on_box] = 950.0
    grip_stats_DEPTH = grip_stats.DEPTH_IN_COLOR
    try:
        grip_stats.DEPTH_IN_COLOR = (0.0, 0.0, 0.0)
        it = grip_stats.item_at_hand(depth.astype(np.uint16), K, cam, np.array([0.5, 0.0, 0.74]), step=1)
    finally:
        grip_stats.DEPTH_IN_COLOR = grip_stats_DEPTH
    assert it is not None
    assert abs(it["table_z"] - 0.70) < 0.01 and abs(it["height"] - 0.05) < 0.01
    assert abs(it["centre"][0] - 0.5) < 0.01 and abs(it["centre"][1]) < 0.01


def test_grip_prior_ranks_by_data():
    from roplay.learn.grip_prior import GripPrior, tilt_from_vertical

    assert tilt_from_vertical("r:side25@+35~") == 65.0 and tilt_from_vertical("l:topa") == 0.0
    p = GripPrior(tilts={"box": [55.0, 57.0, 60.0, 62.0], "bottle_upright": [88.0, 89.0, 90.0]})
    assert p.weight("r:side25", "cube") > p.weight("r:side0", "cube") > 0
    assert p.weight("r:side0", "can") > p.weight("r:topa", "can")
    assert p.weight("r:topa", "can") >= 0.05  # never rules a grip out
    assert p.extra_options([0.6, -0.1, 0.05], 0.06, 0.0, [0.2, 0.15], 0.15)  # wider than the jaws: edge pinches
    assert not p.extra_options([0.6, -0.1, 0.05], 0.1, None, None, 0.06)


def test_grip_scorer_learns_a_simple_rule():
    from roplay.learn.grip_scorer import GripScorer, features

    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(400):
        t = rng.uniform(0, 90)
        X.append(features(t, 0.5, 0.12, 0.066, True, 0.5))
        y.append(1 if t > 45 else 0)  # horizontal grips hold, steep ones don't
    sc = GripScorer.fit(np.array(X), np.array(y))
    assert sc.p_option("r:side0", "can", 0.12, 0.066) > 0.8 > 0.2 > sc.p_option("r:topa", "can", 0.12, 0.066)
