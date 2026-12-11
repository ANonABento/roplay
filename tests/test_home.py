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
