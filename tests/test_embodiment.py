import pytest

from roplay.embodiment import load_profile
from roplay.runtime.g2 import g2math

P = load_profile("agibot_g2_omnipicker")


def test_profile_matches_robot_scripts():
    """configs/robots/agibot_g2_omnipicker.yaml and runtime/g2/g2math.py must agree."""
    assert P.arms["left"].joints == g2math.ARM_L
    assert P.arms["right"].joints == g2math.ARM_R
    assert P.groups["body"] == g2math.BODY and P.groups["head"] == g2math.HEAD
    assert P.end_effectors["right_tool"].joint == g2math.GRIPPER["right"]
    assert P.control.limit_margin_rad == g2math.LIMIT_MARGIN
    for arm in P.arms.values():
        assert P.safety_rules.max_position[arm.joints[3]] == g2math.ELBOW_J4_MAX
    assert all(r.max == g2math.WRIST_DIAMOND for r in P.safety_rules.sum_abs_max)
    # the head's measured command -> peak ratio (12-10): the Thor scripts send the cap / it
    from roplay.runtime.g2.profile_extra import section

    head, src = section(P, "head_motion")
    assert src == "profile" and head["command_peak_ratio"] == g2math.HEAD_PEAK_RATIO
    assert abs(g2math.head_command_vel(0.3) * g2math.HEAD_PEAK_RATIO - 0.3) < 1e-12


@pytest.mark.parametrize("width_mm, angle", [(120, -0.8), (90, -0.6), (60, -0.4), (30, -0.2), (0, 0.0)])
def test_gripper_calibration_matches_ruler(width_mm, angle):
    g = P.end_effectors["right_tool"]
    exp = max(angle, g2math.GRIPPER_OPEN)
    assert g.command_for_width(width_mm / 1000) == pytest.approx(exp, abs=1e-6)
    assert g.command_for_width(width_mm / 1000) == pytest.approx(g2math.gripper_angle_for_width(width_mm / 1000))
    assert g.width_for_command(-0.4) == pytest.approx(0.060)


def test_safe_range_applies_margin_and_elbow_cap():
    assert P.safe_range("idx64_arm_r_joint4") == pytest.approx((-2.4959 + 0.035, -0.1))
    assert P.safe_range("idx61_arm_r_joint1") == pytest.approx((-3.0718 + 0.035, 3.0718 - 0.035))


def test_profile_rejects_dangling_references(tmp_path):
    import yaml
    d = yaml.safe_load(open("configs/robots/agibot_g2_omnipicker.yaml"))
    d["arms"]["right"]["end_effector"] = "no_such_tool"
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_profile(f)
