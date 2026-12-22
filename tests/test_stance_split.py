"""motion/stance.py is split into modules beside it (stance_common, stance_chooser, stance_verify, stance_clear, and
GrabPlanner's methods as mixins in stance_fit, stance_reach). This pins what the split must keep, as it was in the
one-file stance.py (0f686d61, 2,106 lines): every module-level name still importable from stance, every
GrabPlanner / StanceChooser method (each defined once), the constants' values, one shared object per name, the readers
of the names tests and scripts set on stance staying in stance.py, and the new modules never importing stance back.
Plus characterization tests for moved pieces no other test names."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from roplay.motion import stance

MOTION = Path(stance.__file__).resolve().parent
NEW = ["stance_common", "stance_chooser", "stance_verify", "stance_clear", "stance_fit", "stance_reach"]

NAMES = [  # stance.py's module-level names before the split (imports included)
    "BASE_JOINTS", "BOX_FACE_MAX_DEG", "CHECK_RIDING_ARMS", "COM_MARGIN", "Check", "Dict", "EmbodimentProfile",
    "FALLBACK_OPEN_MARGIN_M", "FIT_BACK_PREFER", "FIT_CHUNKS", "FIT_PAR_MIN", "FLOOR_MARGIN", "FREE_MISS",
    "GOOD_ENOUGH", "GRAB_SPEED_M_S", "GRIP_CONE_DEG", "GrabPlan", "GrabPlanner", "GripOption", "LEAN_SAG", "LIFT_CLEAR",
    "LIFT_CUT_STEPS", "LIFT_NEAR", "List", "MAX_SHIFT", "MAX_TURN", "MOUNT_BASE_XY", "Mapping", "OTHER_ARM_GAP",
    "OTHER_ARM_SAMPLES", "Optional", "PART_PINCH", "PAYLOAD_KG", "PER_GRIP", "PICK_AZIMUTHS_DEG", "PICK_LIFT",
    "PICK_LIFT_M", "PICK_LIFT_MAX", "PICK_LIFT_MIN", "PICK_TILTS_DEG", "PRE_GRASP_M", "REACH_GAP", "REACH_SAMPLES",
    "REACH_SPEED_X", "REFINE_MAX", "REFINE_STEPS", "ROBOT_BODY", "ReachMap", "SHALLOW_TILTS", "SHAPE_GRIP_DEEPER",
    "SHORT_ITEM", "SIDE_FROM_TOP", "Sequence", "Stance", "StanceChooser", "TIP_BACK_STEP", "TOP_GRIP_DEPTH",
    "TORSO_REFITS", "TORSO_REFIT_MAX", "TWIN_ATOL", "TWIN_GAP", "TWIN_SAMPLES", "Tuple", "UNSEEN_PLAN_MARGIN",
    "W_SHIFT", "W_TORSO", "W_TURN", "Waypoint", "_BODY_GEOMS", "_blend", "_cut_lift", "_free_ik", "_hull",
    "_inside_margin", "_lift_at_least", "_link_travel", "_mount_body", "_rides_clear", "_straight_lift", "_tip_back",
    "annotations", "body_clearance", "clear_options", "copy", "dataclass", "field", "floor_gap", "math", "max_opening",
    "model_joint_names", "mujoco", "np", "pick_options", "reference_torso", "replace", "same_arm_twin", "set_gripper",
    "shift_dir", "shift_point", "shifted_pose", "smooth_score_base", "spec_max_opening", "turn_z_to", "verify_in_scene",
    "world_waypoints",
]
PLANNER_METHODS = [  # GrabPlanner's own attributes before the split (no static / class methods, no properties)
    "__init__", "_fit_at", "_fit_one", "_fit_stop", "_floor_back", "_leaned", "_lines", "_nudged", "_plan",
    "_reach_miss", "_shortlist", "_shoulder_base", "_shut_on_the_way", "_stop_obs", "_swept", "_tip_back_max",
    "_unseen", "_verify", "_verify_one", "fit_fingers", "ghost", "lift_clear", "plan", "plan_with", "recheck",
]
CHOOSER_METHODS = ["__init__", "_choose", "_reach", "_set", "_support_polygon", "choose", "com_margin_at", "evaluate",
                   "torso_frame"]
CONSTS = {  # the values, as they were
    "BASE_JOINTS": "('base_x', 'base_y', 'base_yaw')",
    "BOX_FACE_MAX_DEG": "90.0",
    "CHECK_RIDING_ARMS": "False",
    "COM_MARGIN": "0.06",
    "FALLBACK_OPEN_MARGIN_M": "0.03",
    "FIT_BACK_PREFER": "0.01",
    "FIT_CHUNKS": "3",
    "FIT_PAR_MIN": "24",
    "FLOOR_MARGIN": "0.001",
    "FREE_MISS": "0.01",
    "GOOD_ENOUGH": "0.45",
    "GRAB_SPEED_M_S": "0.08",
    "GRIP_CONE_DEG": "15.0",
    "LEAN_SAG": "0.01",
    "LIFT_CLEAR": "0.03",
    "LIFT_CUT_STEPS": "6",
    "LIFT_NEAR": "0.06",
    "MAX_SHIFT": "0.25",
    "MAX_TURN": "0.35",
    "MOUNT_BASE_XY": "(0.09, 0.0)",
    "OTHER_ARM_GAP": "0.01",
    "OTHER_ARM_SAMPLES": "12",
    "PART_PINCH": "0.01",
    "PAYLOAD_KG": "0.5",
    "PER_GRIP": "3",
    "PICK_AZIMUTHS_DEG": "(0.0, -35.0, 35.0, -65.0, 65.0)",
    "PICK_LIFT": "0.12",
    "PICK_LIFT_M": "0.12",
    "PICK_LIFT_MAX": "0.25",
    "PICK_LIFT_MIN": "0.03",
    "PICK_TILTS_DEG": "(0.0, 25.0, 50.0)",
    "PRE_GRASP_M": "0.09",
    "REACH_GAP": "0.003",
    "REACH_SAMPLES": "12",
    "REACH_SPEED_X": "1.5",
    "REFINE_MAX": "0.1",
    "REFINE_STEPS": "3",
    "ROBOT_BODY": "('body_', 'head_', 'base_link', 'chassis')",
    "SHALLOW_TILTS": "(0.0, 10.0)",
    "SHAPE_GRIP_DEEPER": "0.015",
    "SHORT_ITEM": "0.09",
    "SIDE_FROM_TOP": "(0.025, 0.03)",
    "TIP_BACK_STEP": "0.001",
    "TOP_GRIP_DEPTH": "0.03",
    "TORSO_REFITS": "3",
    "TORSO_REFIT_MAX": "0.2",
    "TWIN_ATOL": "0.0001",
    "TWIN_GAP": "0.02",
    "TWIN_SAMPLES": "12",
    "UNSEEN_PLAN_MARGIN": "0.01",
    "W_SHIFT": "0.5",
    "W_TORSO": "0.15",
    "W_TURN": "0.2",
}
# names something outside sets on the stance module -> the functions that read them (which must be stance.py's own, so
# the name they read is the one that was set): tests/test_reach_prune_1215.py swaps verify_in_scene;
# scripts/learn/bench_prior.py sets SHALLOW_TILTS and pick_options
SET_ON_STANCE = {"verify_in_scene": ["recheck", "_verify_one"], "SHALLOW_TILTS": ["_plan"], "pick_options": ["_plan"]}


def _modules():
    import importlib

    return [importlib.import_module(f"roplay.motion.{n}") for n in NEW if (MOTION / f"{n}.py").is_file()]


def _owners(cls, name):
    return [c for c in cls.__mro__[:-1] if name in vars(c)]  # (object's own __init__ aside)


# --- what the split must keep ---------------------------------------------------------------------------------
def test_every_old_name_is_still_on_stance():
    missing = [n for n in NAMES if not hasattr(stance, n)]
    assert not missing, missing


def test_constants_keep_their_values():
    got = {n: repr(getattr(stance, n)) for n in CONSTS}
    assert got == CONSTS
    assert isinstance(stance._BODY_GEOMS, dict)


def test_every_method_is_there_and_defined_once():
    for cls, methods in ((stance.GrabPlanner, PLANNER_METHODS), (stance.StanceChooser, CHOOSER_METHODS)):
        for name in methods:
            owners = _owners(cls, name)
            assert len(owners) == 1, (cls.__name__, name, owners)
            assert inspect.isfunction(vars(owners[0])[name]), (cls.__name__, name)  # plain methods, as before
        own = {n for c in cls.__mro__[:-1] for n in vars(c) if inspect.isfunction(vars(c)[n])}
        assert own == set(methods), (cls.__name__, sorted(own ^ set(methods)))  # none added, none lost


def test_one_shared_object_per_name():
    """A name re-exported by stance is the new module's own object (one cache, one class, one function)."""
    for mod in _modules():
        for n in NAMES:
            if n in vars(mod) and getattr(vars(mod)[n], "__module__", None) == mod.__name__:
                assert getattr(stance, n) is vars(mod)[n], (mod.__name__, n)
    for mod in _modules():
        if "_BODY_GEOMS" in vars(mod):
            assert mod._BODY_GEOMS is stance._BODY_GEOMS
    assert stance.GrabPlanner.__name__ == "GrabPlanner" and stance.GrabPlanner.__module__ == "roplay.motion.stance"


def test_new_modules_never_import_stance_back():
    for n in NEW:
        f = MOTION / f"{n}.py"
        if not f.is_file():
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "roplay.motion.stance", n
                assert not (node.module == "roplay.motion" and any(a.name == "stance" for a in node.names)), n
            elif isinstance(node, ast.Import):
                assert all(a.name != "roplay.motion.stance" for a in node.names), n


def test_readers_of_names_set_on_stance_stay_in_stance():
    for name, readers in SET_ON_STANCE.items():
        for r in readers:
            fn = vars(_owners(stance.GrabPlanner, r)[0])[r]
            assert fn.__module__ == "roplay.motion.stance" and fn.__globals__ is vars(stance), (name, r)
            assert name in fn.__code__.co_names, (name, r)
    # and no function outside stance.py reads them as a global of its own module
    for mod in _modules():
        for obj in list(vars(mod).values()):
            fns = [obj] if inspect.isfunction(obj) else \
                [v for v in vars(obj).values() if inspect.isfunction(v)] if inspect.isclass(obj) else []
            for fn in fns:
                if fn.__module__ != mod.__name__:
                    continue
                if mod.__name__.endswith("stance_verify") and fn.__name__ == "verify_in_scene":
                    continue
                hit = [n for n in SET_ON_STANCE if n in fn.__code__.co_names and n in fn.__globals__]
                assert not hit, (mod.__name__, fn.__name__, hit)


def test_interim_heuristics_block_and_pick_options_stay_in_stance_py():
    src = (MOTION / "stance.py").read_text()
    assert "INTERIM hand-tuned grasp heuristics" in src and "Bench day collects" in src
    assert stance.pick_options.__module__ == "roplay.motion.stance"
    for n in ("TOP_GRIP_DEPTH", "SHORT_ITEM", "SIDE_FROM_TOP", "FIT_BACK_PREFER", "PART_PINCH", "SHAPE_GRIP_DEEPER",
              "SHALLOW_TILTS", "PICK_TILTS_DEG", "PICK_AZIMUTHS_DEG", "PRE_GRASP_M", "GRIP_CONE_DEG"):
        assert f"\n{n} = " in src, n


def test_stance_py_and_the_new_modules_are_small():
    for n in ["stance"] + NEW:
        f = MOTION / f"{n}.py"
        if f.is_file() and (n != "stance" or _modules()):
            assert len(f.read_text().splitlines()) < 800, n


# --- characterization: moved pieces no other test names ---------------------------------------------------------
def test_hull_and_inside_margin():
    pts = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.0]])
    hull = stance._hull(pts)
    assert hull.tolist() == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]  # counter-clockwise, inner points dropped
    assert stance._hull(pts[:2]).tolist() == [[0.0, 0.0], [1.0, 1.0]]  # fewer than 3: sorted, as they are
    assert stance._inside_margin(hull, np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert stance._inside_margin(hull, np.array([0.9, 0.5])) == pytest.approx(0.1)
    assert stance._inside_margin(hull, np.array([1.2, 0.5])) == pytest.approx(-0.2)


def test_shift_point_dir_and_shifted_pose():
    sh = (0.1, -0.2, math.pi / 2)
    assert stance.shift_point([0.6, 0.3, 0.9], sh) == pytest.approx([0.5, -0.5, 0.9])
    assert stance.shift_point([0.6, 0.3, 0.9], (0.0, 0.0, 0.0)).tolist() == [0.6, 0.3, 0.9]
    assert stance.shift_dir(None, sh) is None
    assert stance.shift_dir([1.0, 0.0, 0.5], sh) == pytest.approx([0.0, -1.0, 0.5])
    assert stance.shifted_pose((1.0, 2.0, math.pi / 2), (0.1, -0.2, 0.3)) == pytest.approx((1.2, 2.1, math.pi / 2 + 0.3))
    assert stance.shifted_pose((1.0, 2.0, 0.5), (0.0, 0.0, 0.0)) == (1.0, 2.0, 0.5)


def test_world_waypoints_and_blend():
    W = stance.Waypoint
    wps = [W(np.array([0.5, 0.1, 0.2]), np.array([1.0, 0.0, 0.0])), W(np.array([0.0, 0.0, 0.0]))]
    (p0, a0), (p1, a1) = stance.world_waypoints(wps, (1.0, 2.0, math.pi / 2), 0.3)
    assert p0 == pytest.approx([0.9, 2.5, 0.5]) and a0 == pytest.approx([0.0, 1.0, 0.0])
    assert p1 == pytest.approx([1.0, 2.0, 0.3]) and a1 is None
    path = stance._blend({"a": 0.0, "b": 1.0, "only0": 5.0}, {"a": 1.0, "b": 3.0, "only1": 9.0}, n=4)
    assert [sorted(q) for q in path] == [["a", "b"]] * 4  # the names both have; the start excluded, the end included
    assert [q["a"] for q in path] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert [q["b"] for q in path] == pytest.approx([1.5, 2.0, 2.5, 3.0])
    assert len(stance._blend({"a": 0.0}, {"a": 1.0})) == 12


def test_turn_z_to():
    R = np.eye(3)
    assert stance.turn_z_to(R, np.array([0.0, 0.0, 2.0])) is R  # already there: untouched
    assert stance.turn_z_to(R, np.array([0.0, 0.0, -1.0])).tolist() == np.diag([1.0, -1.0, -1.0]).tolist()
    T = stance.turn_z_to(R, np.array([3.0, 0.0, 0.0]))
    assert T == pytest.approx(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]))  # about y, the least turn
    a = np.array([0.3, -0.4, 0.5])
    T = stance.turn_z_to(R, a)
    assert T[:, 2] == pytest.approx(a / np.linalg.norm(a)) and T.T @ T == pytest.approx(np.eye(3), abs=1e-12)


def test_model_joint_names():
    import mujoco

    m = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><joint name='j0' type='hinge'/><geom size='0.1'/>"
        "<body pos='0 0 0.3'><joint name='j1' type='slide'/><geom size='0.1'/></body></body></worldbody></mujoco>")
    assert stance.model_joint_names(m) == ["j0", "j1"]


class _Sweep:
    """A stand-in for clearance.Clearance: `sweep` answers from a rule on the poses, and counts its calls."""

    def __init__(self, rule):
        self.rule, self.calls = rule, []

    def sweep(self, poses, item, ride=(), any_part=False):
        self.calls.append((poses, tuple(item), tuple(ride), any_part))
        return self.rule(poses)


def _pick(lift=0.12):
    a = np.array([0.0, 0.0, -1.0])
    W = stance.Waypoint
    return stance.GripOption(name="g", finger=np.array([0.0, 1.0, 0.0]),
                             waypoints=[W(np.array([0.5, 0.0, 0.39]), a), W(np.array([0.5, 0.0, 0.30]), a),
                                        W(np.array([0.5, 0.0, 0.30 + lift]), a)])


def test_straight_lift():
    assert stance._straight_lift(_pick(0.12)) == pytest.approx(0.12)
    opt = _pick()
    opt.waypoints[2].pos = np.array([0.6, 0.0, 0.42])  # not straight up: no lift
    assert stance._straight_lift(opt) is None
    opt = _pick()
    opt.waypoints = opt.waypoints[:2]
    assert stance._straight_lift(opt) is None
    assert stance._straight_lift(_pick(0.0)) is None


def test_cut_lift_finds_the_highest_clear_lift_less_the_slack():
    from roplay.motion.ik import PLAN_SLACK

    opt = _pick(0.12)
    poses = [(np.asarray(w.pos, float), np.eye(3)) for w in opt.waypoints]
    cl = _Sweep(lambda p: (0.0, "") if p[2][0][2] <= 0.30 + 0.08 else (-0.01, "deck"))  # clear up to an 8 cm lift
    cut = stance._cut_lift(opt, cl, poses, 0.12, 0.03, ("item",), ())
    assert len(cl.calls) == 1 + stance.LIFT_CUT_STEPS
    assert 0.08 - (0.12 - 0.03) / 2 ** stance.LIFT_CUT_STEPS - PLAN_SLACK <= cut <= 0.08 - PLAN_SLACK
    blocked = _Sweep(lambda p: (-0.01, "deck"))
    assert stance._cut_lift(opt, blocked, poses, 0.12, 0.03, ("item",), ()) is None and len(blocked.calls) == 1
    low = _Sweep(lambda p: (0.0, "") if p[2][0][2] <= 0.30 + 0.03 else (-0.01, "deck"))
    assert stance._cut_lift(opt, low, poses, 0.12, 0.03, ("item",), ()) == 0.03  # never under min_lift


def test_tip_back_backs_out_by_the_least_step():
    opt = _pick()
    cl = _Sweep(lambda p: (0.0, "") if p[1][0][2] >= 0.30 + 0.0025 else (-0.004, "tray_0 (left tip)"))
    wps, poses = stance._tip_back(opt, cl, (0.0, 0.0, 0.0), 0.0, np.eye(3), ("tray_0",), (), 0.01)
    assert len(cl.calls) == 3  # 1 mm, 2 mm, 3 mm
    assert [w.pos[2] for w in wps] == pytest.approx([0.393, 0.303, 0.423]) and poses[1][0] == pytest.approx(wps[1].pos)
    assert [w.pos[2] for w in opt.waypoints] == pytest.approx([0.39, 0.30, 0.42])  # the grip itself untouched
    never = _Sweep(lambda p: (-0.004, "tray_0 (left tip)"))
    assert stance._tip_back(opt, never, (0.0, 0.0, 0.0), 0.0, np.eye(3), ("tray_0",), (), 0.005) is None
    assert len(never.calls) == 5
    other = _Sweep(lambda p: (-0.004, "table"))  # another part is the worst now: that's for the caller to judge
    assert stance._tip_back(opt, other, (0.0, 0.0, 0.0), 0.0, np.eye(3), ("tray_0",), (), 0.005) is not None
    opt.waypoints[1].approach = None
    assert stance._tip_back(opt, cl, (0.0, 0.0, 0.0), 0.0, np.eye(3), ("tray_0",), (), 0.01) is None


def test_clear_options_cuts_a_blocked_lift_and_names_a_blocked_grip():
    from roplay.motion.ik import PLAN_SLACK

    cl = _Sweep(lambda p: (0.0, "") if p[2][0][2] <= 0.30 + 0.08 else (-0.013, "deck"))
    a, b = _pick(0.12), _pick(0.12)
    b.finger = None  # no full rotation: kept unchecked
    keep, why = stance.clear_options([a, b], cl, (0.0, 0.0, 0.0), 0.0, item=("can",), min_lift=0.03)
    assert keep == [0, 1] and why == []
    assert 0.30 + 0.07 < a.waypoints[2].pos[2] <= 0.30 + 0.08 - PLAN_SLACK and b.waypoints[2].pos[2] == pytest.approx(0.42)
    c = _pick(0.12)
    keep, why = stance.clear_options([c], cl, (0.0, 0.0, 0.0), 0.0, item=("can",))  # no min_lift: lifts as given
    assert keep == [] and why == ["g: gripper 13 mm too close to deck"]
    assert c.waypoints[2].pos[2] == pytest.approx(0.42)


def _stance(shift):
    return stance.Stance(arm="right", torso={}, shift=shift, option=0, score=1.0, com_margin=0.1, cost=0.0)


def test_stop_obs_reads_the_stop_only_when_the_base_may_move():
    GP = stance.GrabPlanner
    obs = [[1.0, 0.0], [1.0, 0.1]]
    got = GP._stop_obs(NS(stop_obstacles=lambda: obs, allow_base=True), [_stance((0.0, 0.0, 0.0))])
    assert isinstance(got, np.ndarray) and got.tolist() == obs
    assert GP._stop_obs(NS(stop_obstacles=None, allow_base=True), []) is None
    assert GP._stop_obs(NS(stop_obstacles=lambda: obs, allow_base=False), []) is None
    assert GP._stop_obs(NS(stop_obstacles=lambda: None, allow_base=True), []) is None

    def broken():
        raise RuntimeError("no scan")

    assert GP._stop_obs(NS(stop_obstacles=broken, allow_base=True), []) is None
    assert GP._stop_obs(NS(), []) is None  # (a double built without __init__)


def test_fit_stop_cuts_a_base_move_the_stop_would_end(monkeypatch):
    from roplay.runtime.navigation import watch

    GP = stance.GrabPlanner
    still, move = _stance((0.0, 0.0, 0.2)), _stance((0.06, 0.08, 0.1))
    assert GP._fit_stop(NS(), move) == (move, None)  # no view of the stop: as it is
    assert GP._fit_stop(NS(_stop_now=np.zeros((1, 2))), still) == (still, None)  # no base move to cut
    seen = []
    monkeypatch.setattr(watch, "move_end", lambda obs, shift: (seen.append(shift), (0.5, -0.02))[1])
    cut, why = GP._fit_stop(NS(_stop_now=np.zeros((1, 2))), move)
    assert seen == [move.shift] and cut.shift == pytest.approx((0.03, 0.04, 0.1))
    assert why == ("base move 10.0 cm cut to 5.0 cm: the obstacle stop would end it there (-2.0 cm of room past its "
                   "end)")
    assert cut.notes == [why] and move.notes == [] and cut is not move
    monkeypatch.setattr(watch, "move_end", lambda obs, shift: (1.0, 0.3))
    assert GP._fit_stop(NS(_stop_now=np.zeros((1, 2))), move) == (move, None)


class _GapIK:
    def __init__(self, gaps):
        self.gaps, self.q, self.sets = gaps, None, 0

    def set_joints(self, q):
        self.q, self.sets = q, self.sets + 1

    def min_gap(self):
        return self.gaps(self.q)


def test_swept_names_the_reach_or_the_glide():
    GP = stance.GrabPlanner
    trace = [{"j": 0.01 * k} for k in range(30)]
    glide = [{"j": 1.0}, {"j": 1.1}]
    clear = _GapIK(lambda q: 0.05)
    assert GP._swept(NS(iks={"right": clear, "left": None}), trace, glide, "right") is None
    reach = _GapIK(lambda q: 0.001 if 0.10 <= q["j"] < 0.2 else 0.05)
    assert GP._swept(NS(iks={"right": reach}), trace, glide, "right") == \
        "the reach passes 1 mm from something (right arm)"
    late = _GapIK(lambda q: 0.002 if q["j"] > 1.05 else 0.05)
    assert GP._swept(NS(iks={"right": late}), trace, glide, "right") == \
        "the glide onto the planned arm shape passes 2 mm from something (right arm)"
    parked = _GapIK(lambda q: 0.002)  # starts closer than REACH_GAP and stays there: not a sweep
    assert GP._swept(NS(iks={"right": parked}), trace, glide, "right") is None
