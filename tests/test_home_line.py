"""RESET's straight way home, checked in the twin (roplay/runtime/g2/home_line.py; 12-10 review B14)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
from roplay.runtime.g2 import home_line as H  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# the power-on rest pose and the 12-10 tucked start pose (Thor poses.json), the robot's torso as on 12-10
DEFAULT = {"idx21_arm_l_joint1": 1.29189, "idx22_arm_l_joint2": -1.5972, "idx23_arm_l_joint3": -1.56698,
           "idx24_arm_l_joint4": -1.56787, "idx25_arm_l_joint5": -0.0058, "idx26_arm_l_joint6": 3e-05,
           "idx27_arm_l_joint7": -0.0166, "idx61_arm_r_joint1": -1.38553, "idx62_arm_r_joint2": -1.54696,
           "idx63_arm_r_joint3": 1.56584, "idx64_arm_r_joint4": -1.56627, "idx65_arm_r_joint5": 0.00079,
           "idx66_arm_r_joint6": -0.00037, "idx67_arm_r_joint7": 0.05026}
TUCKED = {"idx21_arm_l_joint1": 0.9914, "idx22_arm_l_joint2": -0.9491, "idx23_arm_l_joint3": -1.9667,
          "idx24_arm_l_joint4": -2.35, "idx25_arm_l_joint5": -0.0076, "idx26_arm_l_joint6": 0.0032,
          "idx27_arm_l_joint7": -0.0148, "idx61_arm_r_joint1": -1.0834, "idx62_arm_r_joint2": -0.8976,
          "idx63_arm_r_joint3": 1.9658, "idx64_arm_r_joint4": -2.35, "idx65_arm_r_joint5": 0.0013,
          "idx66_arm_r_joint6": 0.0029, "idx67_arm_r_joint7": 0.0485}
BODY = {"idx01_body_joint1": -0.69, "idx02_body_joint2": 1.561, "idx03_body_joint3": -0.865, "idx04_body_joint4": 0.0,
        "idx05_body_joint5": 0.0, "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.353}
SCENE = {"table": {"near_x": 0.392, "depth": 0.68, "length": 1.25, "y": 0.007, "height": 0.782, "yaw": 0.0},
         "items": [{"name": "can", "shape": "cylinder", "dims": [0.036, 0.122], "x": 0.82, "y": -0.35, "yaw": 0.0}]}


def test_the_real_moves_between_the_start_poses_are_clear():
    """RESET default -> tucked (12-10, driven on the robot) and back: the shoulder resting on its mount and the
    upper arm close to the chest at both ends are not collisions."""
    assert H.check({**BODY, **DEFAULT}, TUCKED, SCENE)["ok"]
    assert H.check({**BODY, **TUCKED}, DEFAULT, SCENE)["ok"]


def test_a_line_through_the_table_is_refused():
    raised = json.loads(json.dumps(SCENE))
    raised["table"]["height"] = 1.05  # the same move with the table top at the hands' height
    raised["items"] = []
    r = H.check({**BODY, **DEFAULT}, TUCKED, raised)
    assert not r["ok"] and "table" in r["what"] and r["gap_m"] < 0


def test_a_line_through_the_robot_itself_is_refused():
    """A valid right-arm pose (searched in the twin) whose straight way to `tucked` sweeps the gripper into the hip."""
    q = {**TUCKED, "idx61_arm_r_joint1": -2.196, "idx62_arm_r_joint2": -0.388, "idx63_arm_r_joint3": -1.779,
         "idx64_arm_r_joint4": -1.834}
    assert H.check({**BODY, **q}, {k: q[k] for k in TUCKED})["ok"]  # standing there is fine
    r = H.check({**BODY, **q}, TUCKED)
    assert not r["ok"] and "body_" in r["what"] and 0.1 < r["at"] < 0.9
