"""roplay/motion/grasp_search.py is split into sibling modules (grasp_search_*.py): the old import path keeps every name
it had, each name has one definition, the names tests and scripts set on `roplay.motion.grasp_search` are still read
there, and the pieces that moved answer as before."""

import ast
import pickle
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MOTION = ROOT / "roplay" / "motion"

# what `roplay.motion.grasp_search` offered before the split (2026-12-22, 42246002): its own names and their values ...
CONSTANTS = {
    "SIDE_TILTS_DEG": (0.0, 10.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0),
    "SIDE_TURNS_DEG": (-80.0, -65.0, -50.0, -35.0, -20.0, -10.0, 0.0, 10.0, 20.0, 35.0, 50.0, 65.0, 80.0),
    "BIN_TARGET": 48,
    "TOP_TURNS_DEG": (0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0, 202.5, 225.0, 247.5, 270.0, 292.5, 315.0,
                      337.5),
    "_TOP_OLD": {90.0: "a", 270.0: "a~", 0.0: "b", 180.0: "b~", 45.0: "c", 225.0: "c~", 315.0: "d", 135.0: "d~"},
    "SIDE_DEPTHS": (0.0, 0.015), "DEEP_MAX_TILT": 10.0, "HEIGHT_LEVELS": 4, "SIDE_TOP_MIN": 0.025,
    "TOP_DEPTHS": (0.03, 0.045), "PRE": 0.09, "MOUNT_BASE": (0.09, 0.0), "BOX_FACE_MAX_DEG": 90.0,
    "LEAN_YAWS": (-0.15, 0.15, -0.3, 0.3), "IK_ITERS": 60, "IK_DAMP": 0.02, "ROT_W": 0.25, "STEP_MAX": 0.25,
    "STALL_EVERY": 8, "STALL_FAR": 5.0, "STALL_GAIN": 0.95, "NULL_GAIN": 0.05, "ELBOW_GAIN": 0.3, "FIELD_RES": 0.02,
    "FIELD_SLACK": 0.02, "POINT_STEP": 0.02, "KEEPOUT_SLACK": 0.005, "CHAIN_JUMP": 1.2, "RESTARTS": 4,
    "RESTART_SEED": 20261208, "GROUP_ITERS": 25, "GROUP_GIVE_UP": 0.05, "ALONG_STEPS": 3, "ALONG_ITERS": 15, "TOP_K": 12,
    "EXACT_M": 24, "BIN_CHUNK": 48, "GRASP_CHUNK": 768, "LAZY_CHUNK": 256, "MARGIN_M": 48, "LEAN_COST": 0.2,
    "REACH_SAMPLES": 12, "MARGIN_STEPS": (0.02, 0.04, 0.06), "CLOSER_BEST": 48, "CLOSER_COARSE": 0.06,
    "CLOSER_FINE": 0.01, "BIN_LOW": 0.05, "BIN_RISE": 0.15, "BIN_TURNS": (0.0, -0.4, 0.4, -0.8, 0.8),
    "BIN_TIPS": (0.5, 1.0), "W_CLEAR": 1.0, "CLEAR_CAP": 0.05, "W_MARGIN": 1.0, "W_NATURAL": 0.4, "W_TILT_ROUND": 1.2,
    "W_TOP_ROUND": 0.3, "W_HEIGHT": 0.3, "W_HOLD": 0.25, "HOLD_ACCEL": 5.4, "HOLD_SLIP_FLOOR": 0.2, "W_PRIOR": 1.0,
    "W_BACK": 1.0, "BACK_REF": 0.02, "W_LIMIT": 1.0, "LIMIT_MARGIN": 0.08, "ROW_MEMO": 200000, "ONLY_HEIGHT_TOL": 0.006,
    "REPORT_LIST_MAX": 12, "BIN_SPOT_MARGIN": 0.05,
}
# ... those whose value is an object or depends on the environment (checked by kind) ...
STATE = ["FALLBACK_OFF", "CLOSER_STEPS", "IK_WORK", "_WAIST_TURNS", "_FIELDS", "_PARSE"]
FUNCTIONS = [
    "_side_tilt_max", "row_memo_on", "enabled", "lean_enabled", "waist_turns", "attach", "_quat_mat", "_rot_axis",
    "_rotvec", "_item_sdf", "_field_for", "_frame", "sample", "_family", "near_failed", "only_name", "report_brief",
    "only_match", "_legacy", "hold_cost", "bin_spots_of",
]
CLASSES = ["_Sink", "ArmChain", "WorldField", "Candidates", "RehearsedGrip", "MoveCloser", "Proposal", "GraspSearch"]
METHODS = [
    "__init__", "_surface", "_chain", "_gripper_points_tcp", "propose", "_enough", "_exact_one", "_only", "_only_geom",
    "_waypoints", "_arm_clear", "_trace", "_err", "_solve_grouped", "_solve", "_along", "_lean_ok", "_bin_reach",
    "_margin", "_reaches_at", "_move_closer_item", "_move_closer", "_bin_closer", "_ghost", "_exact", "fall_back", "plan",
]
ALL = ["bin_spots_of", "ArmChain", "WorldField", "GraspSearch", "MoveCloser", "Proposal", "attach", "enabled",
       "lean_enabled", "waist_turns", "near_failed", "sample"]
# ... and the names it imported, which a caller may have taken from it
IMPORTED = ["Callable", "Dict", "List", "Mapping", "Optional", "RULE_MARGIN_RAD", "Sequence", "Tuple", "contextlib",
            "contextvars", "dataclass", "field", "hashlib", "math", "mujoco", "np", "os", "re", "time"]
# Names that code and tests set on `roplay.motion.grasp_search` (monkeypatch.setattr, `gs.BIN_TARGET = 10 ** 9`), on any
# branch as of the split, and the functions that read them: a reader that moved out would keep the old value.
SET_ON_GRASP_SEARCH = {
    "RESTARTS": ["GraspSearch._solve"],  # tests/test_rehearse_speed_1212.py
    "BIN_TARGET": ["GraspSearch.propose"],  # roplay/learn/grasp_labels.py (the label run's own propose)
}
# read where they are set, in grasp_search.py: the switches and the caller's own waist-turn setting
STAY = {"_WAIST_TURNS": ["lean_enabled", "waist_turns"], "FALLBACK_OFF": ["GraspSearch.fall_back"],
        "enabled": ["attach"], "lean_enabled": ["GraspSearch.propose"]}


def _files():
    return [MOTION / "grasp_search.py"] + sorted(MOTION.glob("grasp_search_*.py"))


def _top_level(path):
    """name -> its top-level def / assignment node in `path`."""
    out = {}
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            out.update({t.id: n for t in n.targets if isinstance(t, ast.Name) and t.id != "__all__"})
        elif isinstance(n, ast.AnnAssign):
            out[n.target.id] = n
    return out


def _functions(path):
    """'name' / 'Class.method' -> its def node in `path` (GraspSearch's mixins count as GraspSearch)."""
    out = {}
    for name, n in _top_level(path).items():
        if isinstance(n, ast.FunctionDef):
            out[name] = n
        elif isinstance(n, ast.ClassDef):
            cls = "GraspSearch" if name.endswith("Mixin") else name
            out.update({f"{cls}.{m.name}": m for m in n.body if isinstance(m, ast.FunctionDef)})
    return out


def _names_read(node):
    return {x.id for x in ast.walk(node) if isinstance(x, ast.Name)}


def test_the_old_import_path_keeps_every_name():
    from roplay.motion import grasp_search as G

    assert Path(G.__file__).resolve() == MOTION / "grasp_search.py"  # this checkout's
    missing = [n for n in list(CONSTANTS) + STATE + FUNCTIONS + CLASSES + IMPORTED if not hasattr(G, n)]
    assert not missing, missing
    for name, value in CONSTANTS.items():
        assert getattr(G, name) == value and type(getattr(G, name)) is type(value), name
    assert all(callable(getattr(G, f)) and getattr(G, f).__name__ == f for f in FUNCTIONS)
    assert all(isinstance(getattr(G, c), type) and getattr(G, c).__name__ == c for c in CLASSES)
    assert G.__all__ == ALL
    assert isinstance(G.FALLBACK_OFF, bool) and isinstance(G.IK_WORK, list) and len(G.IK_WORK) == 2
    assert isinstance(G._FIELDS, dict) and isinstance(G._PARSE, re.Pattern) and G._PARSE.pattern == r"^(?:[a-z]:)?(side|top)(\d*)"
    assert G._WAIST_TURNS.name == "roplay_grasp_waist_turns" and G._WAIST_TURNS.get() is None
    assert len(G.CLOSER_STEPS) == 30 and all(type(v) is np.float64 for v in G.CLOSER_STEPS)
    assert [float(v) for v in G.CLOSER_STEPS] == [round(0.02 * k, 2) for k in range(1, 31)]
    from roplay.motion import shared

    assert G.RULE_MARGIN_RAD is shared.RULE_MARGIN_RAD
    assert G.ArmChain.row_memo is None and G.ArmChain.ik.__defaults__ == (60, None, True)
    assert G.GraspSearch._along.__defaults__ == (3,)


def test_every_name_has_one_definition_and_none_is_new():
    owners = {}
    for p in _files():
        for name in _top_level(p):
            owners.setdefault(name, []).append(p.name)
    twice = {n: o for n, o in owners.items() if len(o) > 1}
    assert not twice, twice
    mixins = sorted(n for n in owners if n.endswith("Mixin"))  # (how GraspSearch's methods moved: the only new names)
    assert sorted(set(owners) - set(mixins)) == sorted(list(CONSTANTS) + STATE + FUNCTIONS + CLASSES)


def test_graspsearch_keeps_every_method_each_defined_once():
    from roplay.motion import grasp_search as G

    defined = {}
    for p in _files():
        for name in _functions(p):
            if name.startswith("GraspSearch."):
                defined.setdefault(name.split(".", 1)[1], []).append(p.name)
    assert sorted(defined) == sorted(METHODS)
    assert all(len(v) == 1 for v in defined.values()), {k: v for k, v in defined.items() if len(v) > 1}
    for name in METHODS:
        assert callable(getattr(G.GraspSearch, name)), name
    for name in ("_err", "_along"):  # (called on the class and on an instance: static)
        owner = next(c for c in G.GraspSearch.__mro__ if name in vars(c))
        assert isinstance(vars(owner)[name], staticmethod), name
    for base in G.GraspSearch.__mro__[1:-1]:  # the mixins bring methods only: no state, no __init__
        assert base.__name__.endswith("Mixin") and "__init__" not in vars(base), base
    # a subclass that overrides a method and calls up (roplay.learn.grasp_labels.LabelSearch) still reaches it
    class Sub(G.GraspSearch):
        def _enough(self, built, k_out):
            return super()._enough(built, k_out)

        def _bin_reach(self, *a):
            return "sub"

    s = Sub(SimpleNamespace(iks={}))
    s._reach_unseen = {}
    assert s._enough([], 1) is False and s._bin_reach() == "sub" and s.top_k == G.TOP_K and s.last is None


def test_the_parts_never_import_grasp_search_at_module_level():
    """grasp_search.py imports its parts; a part importing it back would be a cycle. (A part doesn't need it inside a
    function either: everything the parts share is in a part.)"""
    for p in _files()[1:]:
        for n in ast.walk(ast.parse(p.read_text())):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [f"{n.module}.{a.name}" for a in n.names] + [n.module] if isinstance(n, ast.ImportFrom) else []
            assert "roplay.motion.grasp_search" not in mods, (p.name, n.lineno)


def test_the_parts_and_grasp_search_share_one_object_per_name():
    import importlib

    from roplay.motion import grasp_search as G

    for p in _files()[1:]:
        mod = importlib.import_module(f"roplay.motion.{p.stem}")
        for name in list(CONSTANTS) + STATE + FUNCTIONS + CLASSES + ["RULE_MARGIN_RAD"]:
            if hasattr(mod, name):
                assert getattr(mod, name) is getattr(G, name), (p.name, name)
    # the module-level state: one cache of fields, one work counter, one waist-turn setting, wherever it is read
    assert G._field_for.__globals__["_FIELDS"] is G._FIELDS
    assert G.ArmChain._ik.__globals__["IK_WORK"] is G.IK_WORK
    assert G.lean_enabled.__globals__["_WAIST_TURNS"] is G.waist_turns.__wrapped__.__globals__["_WAIST_TURNS"] is G._WAIST_TURNS


def test_names_set_on_grasp_search_are_read_in_grasp_search():
    """A function that reads a name set on `roplay.motion.grasp_search` is defined in grasp_search.py itself (and reads
    it as a global there), so the value set is the value used."""
    from roplay.motion import grasp_search as G

    own = _functions(MOTION / "grasp_search.py")
    for name, readers in {**SET_ON_GRASP_SEARCH, **STAY}.items():
        assert hasattr(G, name), name
        for reader in readers:
            assert reader in own, (name, reader)
            assert name in _names_read(own[reader]), (name, reader)
    assert G.GraspSearch._solve.__module__ == G.GraspSearch.propose.__module__ == "roplay.motion.grasp_search"
    assert G.GraspSearch._solve.__globals__ is vars(G) and G.GraspSearch.propose.__globals__ is vars(G)
    # and no other function, in grasp_search.py or a part, reads one of them (it would need the same care)
    for p in _files():
        for fn, node in _functions(p).items():
            for name in set(SET_ON_GRASP_SEARCH) & (_names_read(node) - {fn}):
                assert fn in SET_ON_GRASP_SEARCH[name], (p.name, fn, name)


class _Chain:
    """An arm chain whose IK never reaches: `_solve` goes through every kind of start."""

    lo, hi = np.full(7, -1.0), np.full(7, 1.0)

    def __init__(self):
        self.calls = []

    def project(self, Q):
        return Q

    def ik(self, P, R, Q0, T, iters=None, q_pref=None, elbow=True):
        self.calls.append((len(P), q_pref is None))
        return np.array(Q0, float), np.ones(len(P)), np.zeros(len(P))


def test_values_set_on_grasp_search_reach_their_readers(monkeypatch):
    from roplay.motion import grasp_search as G

    gs = G.GraspSearch(SimpleNamespace(iks={}))
    P, R, T, qa = np.zeros((3, 3)), np.repeat(np.eye(3)[None], 3, 0), np.zeros((3, 0)), np.zeros(7)
    ch = _Chain()
    gs._solve(ch, P, R, T, qa)
    assert ch.calls == [(3, False), (3, False), (12, True)]  # from the arm now, elbow bent, RESTARTS x 3 random starts
    monkeypatch.setattr(G, "RESTARTS", 0)  # as tests/test_rehearse_speed_1212.py switches the restarts off
    ch = _Chain()
    gs._solve(ch, P, R, T, qa)
    assert ch.calls == [(3, False), (3, False)]
    monkeypatch.setattr(G, "RESTARTS", 2)
    ch = _Chain()
    gs._solve(ch, P, R, T, qa)
    assert ch.calls[-1] == (6, True)

    monkeypatch.setattr(G, "FALLBACK_OFF", True)
    assert gs.fall_back(SimpleNamespace(search={})) is False
    monkeypatch.setattr(G, "FALLBACK_OFF", False)
    assert gs.fall_back(SimpleNamespace(search={})) is True
    assert gs.fall_back(SimpleNamespace(search={"move_closer": {"what": "item"}})) is False

    monkeypatch.delenv("ROPLAY_GRASP_LEAN", raising=False)
    assert G.lean_enabled() is True
    with G.waist_turns(False):
        assert G.lean_enabled() is False
    monkeypatch.setenv("ROPLAY_GRASP_LEAN", "0")
    assert G.lean_enabled() is False
    with G.waist_turns(True):
        assert G.lean_enabled() is True


def test_the_small_helpers_answer_as_before(monkeypatch):
    from roplay.motion import grasp_search as G

    assert G._family("r:side25@+35^23d15~") == ("side", 25.0, 23.0)
    assert G._family("topa~") == ("top", 90.0, 0.0) and G._family("x") == ("", 0.0, 0.0)
    legacy = {"r:side20@+50^51~": "side25@+35^51", "side60@f0^3d15": "side50@f0^3d15", "l:topb~": "top",
              "side10@-80": "side0@-65", "side40@+20^20w+17~": "side50@+35^20", "top@338v45": "top"}
    assert {n: G._legacy(n) for n in legacy} == legacy
    assert G.only_name(None) is None and G.only_name("r:topa") == "r:topa"
    g = G.RehearsedGrip("r:topb", "right", [[0.0, 0.0, 0.09], [0.0, 0.0, 0.0], [0.0, 0.0, 0.12]], [0.0, 0.0, -1.0],
                        [1.0, 0.0, 0.0], back_m=0.004)
    assert G.only_name(g) == str(g) == "r:topb"
    assert G.RehearsedGrip.from_dict(g.to_dict()) == g and G.RehearsedGrip.from_dict({"name": "x"}) is None
    assert pickle.loads(pickle.dumps(g)) == g and pickle.loads(pickle.dumps(G.MoveCloser("bin", 0.1))).what == "bin"
    assert G.MoveCloser("item", 0.05).say() == \
        "too far: out of reach for every grip; move the robot ~5 cm closer (or it ~5 cm toward the robot)"
    assert G.MoveCloser("bin", None).say() == "too far: the bin is out of reach with the item held (more than 60 cm off)"
    assert G.MoveCloser("bin", 0.123, sole="left").say() == (
        "too far: the bin is out of reach for the left arm, the only one that takes it; move the robot ~13 cm closer "
        "(or the bin ~13 cm toward the robot)")
    brief = G.report_brief({"a": np.arange(20), "b": (np.float64(1.5), None, {"c": np.int64(3)}), 4: object})
    assert brief == {"a": list(range(12)), "b": [1.5, None, {"c": 3}], "4": "<class 'object'>"}

    P = np.array([[0.05, 0, 0], [0, 0, 0.08], [0.0, 0.0, 0.0], [0.04, 0.03, 0.06]])
    assert [float(x).hex() for x in G._item_sdf(P, (0, 0, 0), (0.06, 0.08, 0.1), None)] == \
        ["0x1.47ae147ae147cp-6", "0x1.eb851eb851eb8p-6", "-0x1.eb851eb851eb8p-6", "0x1.6e5b7d16657e2p-6"]
    assert [float(x).hex() for x in G._item_sdf(P, (0, 0, 0), (0.06, 0.08, 0.1), 0.4)] == \
        ["0x1.07035edda4c70p-6", "0x1.eb851eb851eb8p-6", "-0x1.eb851eb851eb8p-6", "0x1.58e958eb04ec5p-6"]
    np.testing.assert_allclose(G._rotvec(G._rot_axis(np.array([0, 0, 1.0]), np.array([0.3, -1.2]))),
                               [[0, 0, 0.3], [0, 0, -1.2]], atol=1e-12)
    np.testing.assert_allclose(G._rotvec(G._rot_axis(np.array([1.0, 0, 0]), np.array([np.pi]))), [[np.pi, 0, 0]], atol=1e-12)
    assert G._quat_mat([0.5, 0.5, 0.5, 0.5]).tolist() == [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    F = G._frame(np.array([1.0, 0, -1.0]), np.array([0, 1.0, 0.2]))
    np.testing.assert_allclose(F.T @ F, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(F[:, 2], np.array([1.0, 0, -1.0]) / np.sqrt(2), atol=1e-12)
    sink = G._Sink()
    sink.append(1)
    assert sink == []

    monkeypatch.delenv("ROPLAY_SIDE_TILT_MAX", raising=False)
    assert G._side_tilt_max() == 1e9
    c, sh = np.array([0.66, -0.15, 0.06]), {"right": np.array([0.09, -0.2])}
    n_all = len(G.sample(c, 0.12, 0.06, None, ["right"], sh))
    monkeypatch.setenv("ROPLAY_SIDE_TILT_MAX", "20")  # (the sampler asks each time: the grip trials' probe cap)
    C = G.sample(c, 0.12, 0.06, None, ["right"], sh)
    assert G._side_tilt_max() == 20.0 and len(C) < n_all and C.tilt[~C.top].max() == 20.0
    monkeypatch.setenv("ROPLAY_SIDE_TILT_MAX", "x")
    assert G._side_tilt_max() == 1e9
    assert len(C.take([0, 2])) == 2 and C.take([0, 2]).names == [C.names[0], C.names[2]]
    for env, fn in (("ROPLAY_IK_MEMO", G.row_memo_on), ("ROPLAY_GRASP_SEARCH", G.enabled)):
        monkeypatch.delenv(env, raising=False)
        assert fn() is True
        monkeypatch.setenv(env, "0")
        assert fn() is False

    # no such body in the model (a test without a scene): no holding cost
    class NoBody:
        def body(self, name):
            raise KeyError(name)

    cost, info = G.hold_cost(NoBody(), "item_0", C, c)
    assert cost.tolist() == [0.0] * len(C) and info == {}
    assert G.bin_spots_of(SimpleNamespace(venue=None)) is None
    assert G.GraspSearch._err(np.array([0.003]), np.array([0.0]))[0] == pytest.approx(1.0)


def test_quick_test_reaches_grasp_search_from_a_part():
    """scripts/quick_test.py: a change to a part runs what a change to grasp_search.py runs (nothing else imports a part)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("quick_test", ROOT / "scripts" / "quick_test.py")
    qt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qt)
    graph = {m: qt.imports(p) for m, p in qt.py_files().items()}
    for p in _files()[1:]:
        assert qt.facade_of(f"roplay.motion.{p.stem}", graph) == {"roplay.motion.grasp_search"}, p.name
