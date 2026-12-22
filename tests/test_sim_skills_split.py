"""roplay/sim/skills.py is split into sibling modules (skills_*.py): the old import path keeps every name it had,
SimSkills keeps every method, and a name read through `roplay.sim.skills` is the one the moved code uses."""

import inspect
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# what `roplay.sim.skills` offered before the split (2026-12-21, 0c7d7ad4): its own names ...
NAMES = [
    "SHAPES", "CARRY_XY", "REPLAY_START_TOL", "REPLAY_HOLD_MAX_S", "LIFT_SHARE", "LIFT_MIN_M", "LOST_FRACTION",
    "LIFT_EMPTY_SHARE", "CARRY_MIN_Z", "CARRY_SPOTS", "CARRY_TURNS", "RIDE_LEAN_MIN", "RIDE_SLACK", "RIDE_STEPS",
    "RETREAT_FRACS", "CARRY_TILT", "CARRY_DIP", "CARRY_SPEED", "GRASP_TOL", "RELEASE_OPEN_MARGIN_M",
    "RELEASE_OPEN_MAX_M", "FAST_WAITS_ENV", "RELEASE_WAIT_S", "RELEASE_WAIT_FAST_S", "AFTER_RETREAT_S",
    "AFTER_RETREAT_FAST_S", "WIDE_MARGIN_M", "RETREAT_UP", "FINGER_BELOW_TCP", "BIN_ITEM_GAP", "SQUARE_TOL",
    "HELD_TURNS", "BIN_TIP", "BIN_TIP_FAR", "BIN_REACH", "BIN_LOW_ABOVE_FLOOR_M", "BIN_LOW_FINGER_M",
    "BIN_LOW_SLACK_M", "BIN_DEEP_SPOTS",
    "fast_waits_on", "drop_waits", "LiftSlip", "Held", "bin_absent_line", "_receipt_on_error", "_ease",
    "_corner_dip", "bin_low_on", "stop_view", "SimSkills",
]
# ... and the names it imported, which a caller may have taken from it
IMPORTED = ["Interrupted", "PathBlocked", "load_library", "retrieve", "PerceivedObject", "Receipt"]
# ... and SimSkills' own attributes
METHODS = [
    "__init__", "activity", "_avoid", "_log_grip", "_doing", "_squeeze", "_stopped", "_tcp_now", "_bottom_from_tcp",
    "_hold_from_now", "_bottom_in_hand", "now", "wait", "_rc", "_carry", "_straighten_riding", "_carry_path",
    "_square_up", "go_to", "_yaw", "perceive", "_on_table", "look", "_torso_q", "_arm_q", "_pick_again", "pick",
    "_probe_slipped", "say", "act", "_base_frame", "_held_axes", "_binned_now", "_bin_deep_spots", "in_bin",
    "_landed", "_release_at", "_finish_lift", "_lift_path", "_transport", "_came_up_check", "_lift_slipped",
    "_back_replay", "_replay", "_rise_and_retreat", "_retreat", "_retreat_path", "_planned_home", "_retreat_carry",
    "_surface_spots", "_on", "place", "_dropped_on_the_way", "discard", "hand_over",
]
WRAPPED = ["pick", "place", "discard", "hand_over"]  # behind _receipt_on_error: a crash comes back as a receipt


def test_the_old_import_path_keeps_every_name():
    from roplay.sim import skills

    missing = [n for n in NAMES + IMPORTED if not hasattr(skills, n)]
    assert not missing, missing


def test_simskills_keeps_every_method_once():
    from roplay.sim.skills import SimSkills

    missing = [m for m in METHODS if not hasattr(SimSkills, m)]
    assert not missing, missing
    assert isinstance(inspect.getattr_static(SimSkills, "activity"), property)
    for m in WRAPPED:
        assert getattr(SimSkills, m).__name__ == m and hasattr(getattr(SimSkills, m), "__wrapped__"), m
    # no method is defined by two of its classes (one would silently hide the other)
    owners = {}
    for cls in SimSkills.__mro__[:-1]:
        for name, v in vars(cls).items():
            if inspect.isfunction(v) or isinstance(v, property):
                owners.setdefault(name, []).append(cls.__name__)
    twice = {n: o for n, o in owners.items() if len(o) > 1}
    assert not twice, twice


def test_the_small_helpers_answer_as_before(monkeypatch):
    import numpy as np

    from roplay.sim import skills

    assert skills._ease(0.0) == 0.0 and skills._ease(1.0) == 1.0 and skills._ease(0.25) == 0.15625
    assert skills._corner_dip(np.eye(3), (0.1, 0.1, 0.2)) == 0.0
    tipped = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # 90 deg about x
    assert skills._corner_dip(tipped, (0.06, 0.08, 0.2)) == 0.5 * float(np.hypot(0.06, 0.08))
    monkeypatch.delenv("ROPLAY_FAST_WAITS", raising=False)
    monkeypatch.delenv("ROPLAY_BIN_LOW", raising=False)
    assert skills.fast_waits_on() is False and skills.drop_waits() == (0.6, 0.5) and skills.bin_low_on() is True
    monkeypatch.setenv("ROPLAY_BIN_LOW", "off")
    assert skills.bin_low_on() is False
    assert skills.bin_absent_line("can_0").startswith("I can't see the bin, so I won't drop can_0 anywhere.")
    h = skills.Held("can_0", "left", np.zeros(3), 0.066)
    assert h.extents == (0.0, 0.0, 0.0) and h.picked_from is None
    assert issubclass(skills.LiftSlip, skills.Interrupted)


def test_stop_view_is_none_without_a_stop_or_lidars():
    from types import SimpleNamespace

    from roplay.sim.skills import stop_view

    assert stop_view(SimpleNamespace(obstacle_stop=False, profile=SimpleNamespace(lidars=["front"]))) is None
    assert stop_view(SimpleNamespace(obstacle_stop=True, profile=SimpleNamespace(lidars=[]))) is None
    assert stop_view(SimpleNamespace(obstacle_stop=True, profile=SimpleNamespace(lidars=["front"]))) is None  # no scan


def test_bin_deep_spots_set_on_skills_reaches_its_reader():
    """tests/test_bin_deep_after_first.py sets `skills.BIN_DEEP_SPOTS`: the moved _bin_deep_spots reads it there."""
    from roplay.sim import skills, skills_drop

    assert "BIN_DEEP_SPOTS" not in vars(skills_drop)  # (not a copy taken at import)
    src = inspect.getsource(skills.SimSkills._bin_deep_spots)
    assert "from roplay.sim.skills import BIN_DEEP_SPOTS" in src


def test_the_parts_share_one_copy_of_every_name():
    """A part's constants and helpers are skills_common's own objects, and so are `roplay.sim.skills`'."""
    import importlib

    from roplay.sim import skills, skills_common

    parts = [p.stem for p in sorted((ROOT / "roplay" / "sim").glob("skills_*.py")) if p.stem != "skills_common"]
    assert len(parts) >= 8
    for name in NAMES:
        if name in ("SimSkills", "stop_view"):
            continue
        assert getattr(skills, name) is getattr(skills_common, name), name
        for part in parts:
            mod = importlib.import_module(f"roplay.sim.{part}")
            assert getattr(mod, name, getattr(skills_common, name)) is getattr(skills_common, name), (part, name)
    assert skills.Held.__module__ == skills.LiftSlip.__module__ == "roplay.sim.skills_common"


def test_release_opening_literals_stay_named_in_the_parts():
    """tests/test_twin_audit_b2.py reads skills.py's source for the old `min(0.12, ...)` literals: the parts too."""
    for p in sorted((ROOT / "roplay" / "sim").glob("skills*.py")):
        assert "min(0.12," not in p.read_text(), p.name
