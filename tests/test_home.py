"""home.py: start poses (the pure parts; the GDK parts run on the robot)."""

from roplay.runtime.g2 import home


def test_save_load_and_worst(tmp_path):
    p = str(tmp_path / "poses.json")
    assert home.load("default", p) is None
    home.save("default", {"a": 0.1, "b": -0.2}, p)
    home.save("counter", {"a": 0.5, "b": 0.0}, p)
    assert home.load("default", p) == {"a": 0.1, "b": -0.2} and home.load("counter", p)["a"] == 0.5
    assert home.worst({"a": 0.12, "b": 0.1, "c": 9.0}, {"a": 0.1, "b": -0.2}) == ("b", 0.30000000000000004)


def test_profile():
    assert home.minjerk(0) == 0 and home.minjerk(1) == 1 and abs(home.minjerk(0.5) - 0.5) < 1e-12
    assert home.minjerk(-1) == 0 and home.minjerk(2) == 1
    assert home.duration(0.01) == home.MIN_S
    assert abs(home.duration(1.0) - 1.875 / home.GO_VEL) < 1e-9  # peak speed = GO_VEL


def test_no_pose_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(home, "POSES", str(tmp_path / "none.json"))
    assert home.main(["home.py", "check"]) == 1  # refuses before touching the GDK
    assert "no start pose 'default' saved" in capsys.readouterr().out


def test_rest_fills_what_an_old_pose_lacks():
    """A pose saved before 12-12 (arms only): RESET still brings the head (the calibration's pose) and torso back."""
    arms = {"idx21_arm_l_joint1": 0.1, "idx61_arm_r_joint1": -0.1}
    joints, grips = home.full_pose(arms)
    assert joints["idx13_head_joint3"] == 0.3535 and joints["idx11_head_joint1"] == 0.0
    assert joints["idx02_body_joint2"] == home.REST["idx02_body_joint2"] and joints["idx21_arm_l_joint1"] == 0.1
    assert grips == {"left": home.GRIPPER_REST, "right": home.GRIPPER_REST}
    assert not any("base" in k or "wheel" in k for k in joints)  # navigation is never RESET's
    # a pose saved with everything keeps its own values
    saved = {**arms, "idx13_head_joint3": 0.3, home.GRIPPER_NAMES["left"]: -0.4}
    joints, grips = home.full_pose(saved)
    assert joints["idx13_head_joint3"] == 0.3 and grips["left"] == -0.4 and grips["right"] == home.GRIPPER_REST
    assert home.GRIPPER_NAMES["left"] not in joints


def test_gripper_step():
    assert home.gripper_step(0.0, 1.3, 0.0) == "leave"  # closed at rest (12-12 reads: effort 0.2-1.3)
    assert home.gripper_step(-0.785, 0.1, 0.0) == "move"  # open, nothing in it
    assert home.gripper_step(-0.40, 8.0, 0.0) == "holding"  # closed on a can: closing harder would squeeze it
    assert home.gripper_step(-0.40, 0.5, 0.0) == "move"
