"""roplay/motion/grab.py is split into sibling modules (grab_*.py): the old import path keeps every name it had, each
name has one definition, and the names tests and scripts set on `roplay.motion.grab` are still read there."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOTION = ROOT / "roplay" / "motion"

# what `roplay.motion.grab` offered before the split (2026-12-22, 0f686d61): its own names and their values ...
CONSTANTS = {
    "LEAN_VEL": 0.15, "SHIFT_MIN": 0.01, "STAGING_BACK": 0.04, "RETRY_GRASP_ERR": 0.004, "REACH_TOL": 0.03,
    "BASE_OFF_TOL": 0.03, "SETTLE_BEFORE_CLOSE_S": 0.25, "LAND_SHORT_M": 0.004, "MEAS_GRASP_TOL": 0.006,
    "SETTLE_ALLOW_MAX_M": 0.006, "HOLD_AFTER_CLOSE_S": 0.4, "LAND_RETRIES": 1, "STALL_MISS_K": 1.0,
    "STALL_MISS_TOL_M": 0.003, "REAL_MISS_SQUASH_M": 0.010, "STALL_K": 3.0, "STALL_DRIFT_WARN_M": 0.002,
    "STALL_DRIFT_MIN_N": 3, "LIFT_PROBE_UP_M": 0.015, "LIFT_PROBE_HOLD_S": 0.3, "LIFT_PROBE_SAMPLE_S": 0.05,
    "LIFT_PROBE_FALL_M": 0.0005, "LIFT_PROBE_AT_CMD_M": 0.001, "LIFT_PROBE_SPEED": 0.08, "ARM_FRAC_VMAX": 0.6,
    "TORSO_HOLD": 0.01, "REHEARSED_MAX": 0.6, "BODY_GAP": 0.03, "REACH_SAMPLES": 16, "REACH_STEP": 0.015,
    "CORNER_DU": 0.3, "CORNER_RHO": 0.12, "CORNER_N": 10, "REACH_PLAN_ITERS": 150, "LINE_REUSE_TOL": 1e-6,
    "LINE_MEMO": 16, "OPEN_STEP": 0.005, "BACK_LINE_TOL": 0.02, "BACK_START_TOL": 0.03,
}
FUNCTIONS = [
    "stall_miss_log_only", "hold_check_log_only", "_in_range", "torso_targets", "lean_holding_hands", "_stream_rows",
    "reach_while_leaning", "joint_glide", "body_gap", "joint_reach_clear", "blend_corners", "corners_of",
    "turn_on_the_way", "joint_move", "reach_path", "line_reach", "_line_key", "_line_reach", "joint_reach", "bring_in",
    "_approach", "measured_tcp", "static_sag", "settle_allowance", "_free_air_err", "lift_probe_on", "_timed_line",
    "_peak_accel", "lift_probe", "finger_geoms", "open_here", "_call_replay", "reversed_line", "_effort_now",
    "base_moved", "base_off", "after_base_move", "grab", "stall_gate_sigma", "miss_allowance", "stall_expected",
    "_stall_drift", "weigh_at_rest", "_weigh_out",
]
# ... and the names it imported, which a caller may have taken from it
IMPORTED = ["REACH_GAP", "move_tcp", "ArmIK", "GRAB_SPEED_M_S", "GRASP_TOL_M", "REACH_SPEED_X", "max_opening", "Check",
            "GripOption", "Stance", "world_waypoints", "Robot"]
# Names that tests / scripts set on `roplay.motion.grab` (monkeypatch.setattr, `G.STALL_MISS_TOL_M = 1.0`), on any
# branch as of the split, and the functions that read them: a reader that moved out would keep the old value.
SET_ON_GRAB = {
    "measured_tcp": ["grab"],  # tests/test_grab_gates.py
    "lift_probe": ["grab"],  # tests/test_lift_probe.py
    "joint_reach_clear": ["grab", "bring_in"],  # tests/test_rehearsal_speed.py
    "_line_reach": ["line_reach"],  # tests/test_rehearsal_speed.py
    "STALL_MISS_TOL_M": ["miss_allowance"],  # scripts/scorecard_jobs.py, scripts/analysis/replay_pick_1212.py
    "weigh_at_rest": [],  # tests/test_item_memory.py (read by its callers through `roplay.motion.grab`)
    "grab": [],  # tests/test_a1.py, tests/test_sim_skills.py (likewise)
}


def _files():
    return [MOTION / "grab.py"] + sorted(MOTION.glob("grab_*.py"))


def _top_level(path):
    """name -> its top-level def / assignment node in `path`."""
    out = {}
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            out.update({t.id: n for t in n.targets if isinstance(t, ast.Name) and t.id != "__all__"})
    return out


def test_the_old_import_path_keeps_every_name():
    from roplay.motion import grab

    assert Path(grab.__file__).resolve() == MOTION / "grab.py"  # this checkout's
    missing = [n for n in list(CONSTANTS) + FUNCTIONS + IMPORTED if not hasattr(grab, n)]
    assert not missing, missing
    for name, value in CONSTANTS.items():
        assert getattr(grab, name) == value and type(getattr(grab, name)) is type(value), name
    assert all(callable(getattr(grab, f)) and getattr(grab, f).__name__ == f for f in FUNCTIONS)
    from roplay.motion import ik

    assert grab.REACH_GAP is ik.COLLISION_GAP


def test_every_name_has_one_definition_and_none_is_new():
    owners = {}
    for p in _files():
        for name in _top_level(p):
            owners.setdefault(name, []).append(p.name)
    twice = {n: o for n, o in owners.items() if len(o) > 1}
    assert not twice, twice
    assert sorted(owners) == sorted(list(CONSTANTS) + FUNCTIONS)


def test_the_parts_never_import_grab_at_module_level():
    """grab.py imports its parts; a part importing it back would be a cycle (inside a function, at call time, is fine)."""
    for p in _files()[1:]:
        for n in ast.parse(p.read_text()).body:
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [f"{n.module}.{a.name}" for a in n.names] + [n.module] if isinstance(n, ast.ImportFrom) else []
            assert "roplay.motion.grab" not in mods, (p.name, n.lineno)


def test_the_parts_and_grab_share_one_object_per_name():
    import importlib

    from roplay.motion import grab

    for p in _files()[1:]:
        mod = importlib.import_module(f"roplay.motion.{p.stem}")
        for name in list(CONSTANTS) + FUNCTIONS + ["REACH_GAP"]:
            if hasattr(mod, name):
                assert getattr(mod, name) is getattr(grab, name), (p.name, name)


def test_names_set_on_grab_are_read_in_grab():
    """A function that reads a name tests set on `roplay.motion.grab` is defined in grab.py itself (and reads it as a
    global there), so the value set is the value used."""
    from roplay.motion import grab

    own = _top_level(MOTION / "grab.py")
    for name, readers in SET_ON_GRAB.items():
        assert hasattr(grab, name), name
        for reader in readers:
            assert reader in own and getattr(grab, reader).__module__ == "roplay.motion.grab", (name, reader)
            assert name in {x.id for x in ast.walk(own[reader]) if isinstance(x, ast.Name)}, (name, reader)
    # and no other function, in grab.py or a part, reads one of them (it would need the same care)
    for p in _files():
        for fn, node in _top_level(p).items():
            if not isinstance(node, ast.FunctionDef):
                continue
            used = {x.id for x in ast.walk(node) if isinstance(x, ast.Name)} - {fn}
            for name in set(SET_ON_GRAB) & used:
                assert fn in SET_ON_GRAB[name], (p.name, fn, name)
    assert grab._stall_drift.__module__ == "roplay.motion.grab"  # its logger's name (logging.getLogger(__name__))


def test_values_set_on_grab_reach_their_readers(monkeypatch):
    from roplay.motion import grab

    assert grab.miss_allowance(0.072, 0.066, 0.002, False) == 1.0 * 0.002 + 0.003
    assert grab.miss_allowance(0.072, 0.066, 0.002, True) == max(0.005, 0.072 - (0.066 - 0.010 - 0.002 - 0.003))
    monkeypatch.setattr(grab, "STALL_MISS_TOL_M", 1.0)  # as scripts/scorecard_jobs.py switches the miss rule off
    assert grab.miss_allowance(0.072, 0.066, 0.002, False) == 1.002

    asked = []
    monkeypatch.setattr(grab, "joint_reach_clear", lambda iks, now, q_in, sync: asked.append((now, q_in)) or True)
    from roplay.motion import jointplan

    sent = []
    monkeypatch.setattr(jointplan, "stream_joint_path", lambda robot, path, classes=None: sent.append((path, classes)))
    robot = SimpleNamespace(commanded_positions=lambda joints: [0.1 for _ in joints], profile=None)
    iks = {"left": SimpleNamespace(joints=["a", "b"])}
    assert grab.bring_in(robot, iks, {"left": {"a": 0.2, "b": 0.3}}) is True
    assert asked == [({"a": 0.1, "b": 0.1}, {"a": 0.2, "b": 0.3})]
    assert sent == [([{"a": 0.1, "b": 0.1}, {"a": 0.2, "b": 0.3}], "transit")]


def test_the_small_helpers_answer_as_before(monkeypatch):
    from roplay.motion import grab

    assert grab.base_moved((1.0, 2.0, 0.0), (1.5, 2.25, 0.5)) == pytest.approx((0.5, 0.25, 0.5), abs=1e-12)
    m = grab.base_moved((0.0, 0.0, math.pi / 2), (0.0, 1.0, -math.pi))
    assert m[0] == pytest.approx(1.0) and m[1] == pytest.approx(0.0, abs=1e-12) and m[2] == pytest.approx(math.pi / 2)
    line = [{"a": 0.0, "b": 0.0}, {"a": 0.1, "b": 0.0}, {"a": 0.2, "b": 0.0}, {"a": 0.2, "b": 0.1}, {"a": 0.2, "b": 0.2}]
    assert grab.corners_of(line) == [2] and grab.corners_of(line, du_min=1.5) == []
    assert grab.stall_gate_sigma(None, True, override=0.0002) == 0.0002
    assert grab._effort_now(None) is None and grab._effort_now(SimpleNamespace(effort=lambda: 0.12345)) == 0.123
    profile = SimpleNamespace(safe_range=lambda n: (-1.0, 1.0))
    assert grab._in_range(SimpleNamespace(profile=profile), ["a", "b", "c"], [-2.0, 0.5, 1.0]) == [-0.9999, 0.5, 0.9999]
    for env, fn in (("ROPLAY_STALL_MISS", grab.stall_miss_log_only), ("ROPLAY_HOLD_CHECK", grab.hold_check_log_only)):
        monkeypatch.delenv(env, raising=False)
        assert fn() is False
        monkeypatch.setenv(env, " LOG ")
        assert fn() is True
    q = {"a": 0.0}
    assert grab.joint_glide(None, ["a"], q, {"a": 0.7}) is None  # past REHEARSED_MAX: a different arm shape


def test_source_scans_cover_the_parts():
    """Lists of files that name grab.py (the literal speed-cap scan, the grip library's contact-model hash) name its
    parts too: the code they watch moved there."""
    import tests.test_dynamic_speed as ds
    from roplay.learn import grip_library

    parts = [f"roplay/motion/{p.name}" for p in _files()[1:]]
    assert set(parts) <= set(ds.MOTION_FILES)
    assert set(parts) <= set(grip_library.GRIP_FILES)
    assert "roplay/motion/grab.py" in ds.MOTION_FILES and "roplay/motion/grab.py" in grip_library.GRIP_FILES
