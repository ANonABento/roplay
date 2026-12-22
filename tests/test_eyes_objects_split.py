"""roplay/perception/eyes/objects.py is split into sibling modules (objects_*.py): the old import path keeps every name
it had, each name has one definition, and the names tests and the realistic twin set on
`roplay.perception.eyes.objects` are still read there."""

import ast
import importlib
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EYES = ROOT / "roplay" / "perception" / "eyes"
OBJECTS = "roplay.perception.eyes.objects"

# what `roplay.perception.eyes.objects` offered before the split (2026-12-22, 42246002): its own names and values ...
CONSTANTS = {
    "FIT_RMS": 0.004, "MIN_MASK_SCORE": 0.3, "MIN_OBJ_PTS": 25, "SAME_MASK_IOU": 0.5, "ERODE_PX": 2, "SIL_TRIM": 2.0,
    "EDGE_PX": 0.0, "RIM_EDGE_PX": 1.0, "BOX_EDGE_PX": 0.0, "BIN_WORDS": ("bin", "box", "basket", "tray", "container"),
    "TOP_BAND": 0.012, "TOP_FACE": 0.006, "TOP_MIN_PTS": 30, "TOP_DENSE": 0.6, "SQ_TOL": 1.0, "SQ_GAIN": 0.85,
    "SQ_PRIMITIVE": (0.35, 0.85), "SQ_MAX_SIZE": 0.3, "CYL_OVER_BOX_TOP": 0.6, "SQUARE_TOP": -0.02, "DIAGONAL": 1.15,
    "DIAGONAL_FIT": 0.8, "HOLLOW_DROP": 0.02, "HOLLOW_IN": 0.75, "HOLLOW_SHARE": 0.2, "UNSEEN_LOW": 0.03,
    "OPEN_TOP_PCT": 98.0, "COLOUR_EDGE_PX": 0.0, "MASK_OVER_TOP": 0.5, "SPLIT": True, "COVER_MIN": 0.5,
    "SIL_KEEP": 0.96, "TABLE_FRAME_Z_M": 0.01, "COLUMN_OTHERS": 0.1, "PERSON_WORDS": (("person", 0.5), ("hand", 0.5)),
    "PERSON_SHARE": 0.5, "SWEEP_WORDS": (("small object", 0.5),), "SWEEP_PX": (20, 4000), "LOW_OBJECT": 0.03,
    "SWEEP_RANGE": 1.5, "MASK_OVER_BOX": 1.5, "MIN_FOOTPRINT": 0.015, "SPLIT_MIN_PTS": 100, "SPLIT_MIN_GAP": 0.03,
    "SPLIT_TOP_STEP": 0.02, "SPLIT_COLUMN": 0.008,
    "GENERIC": {"one", "thing", "item", "object", "it", "that", "this", "stuff"}, "TIE": 0.15, "ZOOM_TEXT": True,
    "ZOOM_GAIN": 1.4, "LINKS": {"on", "at", "to", "in", "of", "side", "hand", "most"},
    "COMMAND_WORDS": {"pick", "up", "grab", "take", "get", "give", "bring", "fetch", "me", "you", "could", "would"},
    "TUB_TOP_BAND": 0.03, "TUB_BAND": 0.06, "TUB_ALONG": 0.7, "TUB_LO": 0.008, "TUB_HI": 0.75, "TUB_STEP": 0.01,
    "TUB_STEP_PTS": 10, "TUB_MIN_STEPS": 4, "TUB_MIN_SPAN": 0.035, "TUB_MAX_RMS": 0.004, "TUB_MAX_LEAN": 0.4,
    "RIM_HOLD": 99.5, "BIN_RIM_SLACK": 0.02, "TILT_MIN_POINTS": 2000, "TILT_MAX_RESIDUAL_M": 0.006, "TILT_MAX_DEG": 8.0,
}
OTHER_VALUES = ["SUPERLATIVES", "RELATIONS", "_FX"]  # a dict of functions, a compiled pattern, the fx cache
SUPERLATIVE_WORDS = ["big", "biggest", "closest", "farthest", "furthest", "large", "largest", "left", "leftmost",
                     "nearest", "right", "rightmost", "short", "shortest", "small", "smallest", "tall", "tallest"]
RELATIONS_PATTERN = r"\b(left of|right of|next to|behind|in front of|beside|near|on top of|under|between)\b"
FUNCTIONS = [
    "_cloud_uv", "lift", "_iou", "_contains", "_circle", "_min_rect", "_depth_fx", "_squareness", "_top_face",
    "_top_outline", "_rect_yaw", "_rect_at", "_box_rms", "_cyl_rms", "seen_through_top", "_rim_not_front",
    "_rim_circle", "colour_width", "colour_place", "sil_width", "over_top", "choose_superquadric", "fit_shape",
    "mask_rays", "depth_cover", "fit_seen", "_table_frame", "shape_tiers", "_column_box", "_prompts", "_footprint_ok",
    "_surface_under", "look_objects", "objects_from_masks", "_column_top", "_two_means", "split_merged",
    "mark_occlusions", "hollow", "_words", "_noun", "find", "_zoom", "_text_masks", "_far_named", "_vlm_named",
    "_far_hits", "_far_hit", "robot_part", "twin_table_rect", "on_twin_table", "_new_oid", "_off_people", "_at_hand",
    "_promote", "_carve", "_main_blob", "_flat_object", "fit_tub", "bin_meas", "in_bin_rim", "table_tilt",
    "to_tabletop",
]
CLASSES = ["SeenObject", "ObjectView", "NoWorkSurface", "Hit"]
# ... and the names it imported, which a caller may have taken from it
IMPORTED = ["math", "re", "time", "dataclass", "field", "Any", "Dict", "List", "Optional", "Sequence", "Tuple", "np",
            "ndimage", "coo_matrix", "connected_components", "ConvexHull", "cKDTree", "RaisedRegion", "SceneView",
            "Mask", "Segmenter", "PerceivedObject"]
# Names that tests / code set on `roplay.perception.eyes.objects` (monkeypatch.setattr, `O.find = ...`), on any branch
# as of the split, and the functions that read them: a reader that moved out would keep the old value.
SET_ON_OBJECTS = {
    "_top_outline": ["fit_shape"],  # tests/test_eyes_objects.py, tests/test_eyes_corner_hollow.py
    "find": ["look_objects"],  # roplay/orchestrator/realistic_twin.py (other callers read it through the module)
}
# what calls a reader above (straight or through another) has to be where the reader is: a part never imports objects
STAY_WITH_THE_READERS = ["fit_shape", "fit_seen", "shape_tiers", "look_objects", "objects_from_masks", "split_merged",
                         "find", "_promote", "_carve"]


def _files():
    return [EYES / "objects.py"] + sorted(EYES.glob("objects_*.py"))


def _names(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [x.id for t in node.targets for x in ast.walk(t) if isinstance(x, ast.Name) and x.id != "__all__"]
    if isinstance(node, ast.AnnAssign):
        return [node.target.id]
    return []


def _top_level(path):
    """name -> its top-level def / class / assignment node in `path`."""
    return {name: n for n in ast.parse(path.read_text()).body for name in _names(n)}


def test_the_old_import_path_keeps_every_name():
    from roplay.perception.eyes import objects

    assert Path(objects.__file__).resolve() == EYES / "objects.py"  # this checkout's
    every = list(CONSTANTS) + OTHER_VALUES + FUNCTIONS + CLASSES + IMPORTED
    missing = [n for n in every if not hasattr(objects, n)]
    assert not missing, missing
    for name, value in CONSTANTS.items():
        assert getattr(objects, name) == value and type(getattr(objects, name)) is type(value), name
    assert all(callable(getattr(objects, f)) and getattr(objects, f).__name__ == f for f in FUNCTIONS)
    assert all(isinstance(getattr(objects, c), type) and getattr(objects, c).__name__ == c for c in CLASSES)
    assert sorted(objects.SUPERLATIVES) == SUPERLATIVE_WORDS and all(callable(f) for f in objects.SUPERLATIVES.values())
    assert isinstance(objects.RELATIONS, re.Pattern) and objects.RELATIONS.pattern == RELATIONS_PATTERN
    assert isinstance(objects._FX, dict)
    assert issubclass(objects.NoWorkSurface, RuntimeError)
    assert objects.np is np and objects.math is math and objects.re is re
    from roplay.perception.eyes import scene, segment

    assert objects.SceneView is scene.SceneView and objects.Segmenter is segment.Segmenter


def test_every_name_has_one_definition_and_none_is_new():
    owners = {}
    for p in _files():
        for name in _top_level(p):
            owners.setdefault(name, []).append(p.name)
    twice = {n: o for n, o in owners.items() if len(o) > 1}
    assert not twice, twice
    assert sorted(owners) == sorted(list(CONSTANTS) + OTHER_VALUES + FUNCTIONS + CLASSES)


def test_the_parts_never_import_objects():
    """objects.py imports its parts; a part importing it back would be a cycle (and inside a function it would hide
    which module a name set on `objects` is read in)."""
    for p in _files()[1:]:
        for n in ast.walk(ast.parse(p.read_text())):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [f"{n.module}.{a.name}" for a in n.names] + [n.module] if isinstance(n, ast.ImportFrom) else []
            assert OBJECTS not in mods, (p.name, n.lineno)


def test_the_parts_and_objects_share_one_object_per_name():
    from roplay.perception.eyes import objects

    for p in _files()[1:]:
        mod = importlib.import_module(f"roplay.perception.eyes.{p.stem}")
        for name in list(CONSTANTS) + OTHER_VALUES + FUNCTIONS + CLASSES:
            if hasattr(mod, name):
                assert getattr(mod, name) is getattr(objects, name), (p.name, name)


def test_names_set_on_objects_are_read_in_objects():
    """A function that reads a name set on `roplay.perception.eyes.objects` is defined in objects.py itself (and reads
    it as a global there), so the value set is the value used."""
    from roplay.perception.eyes import objects

    own = _top_level(EYES / "objects.py")
    for name, readers in SET_ON_OBJECTS.items():
        assert hasattr(objects, name), name
        for reader in readers:
            fn = getattr(objects, reader)
            assert reader in own and fn.__module__ == OBJECTS and fn.__globals__ is vars(objects), (name, reader)
            assert name in {x.id for x in ast.walk(own[reader]) if isinstance(x, ast.Name)}, (name, reader)
    # and no other function, in objects.py or a part, reads one of them (it would need the same care)
    for p in _files():
        for fn, node in _top_level(p).items():
            if not isinstance(node, ast.FunctionDef):
                continue
            used = {x.id for x in ast.walk(node) if isinstance(x, ast.Name)} - {fn}
            for name in set(SET_ON_OBJECTS) & used:
                assert fn in SET_ON_OBJECTS[name], (p.name, fn, name)
    for fn in STAY_WITH_THE_READERS:
        assert fn in own and getattr(objects, fn).__module__ == OBJECTS, fn


EYE = np.array([0.0, 0.0, 1.45])
TABLE = 0.76
FX = 305.5


def _cyl_front(rng, cx, cy, r, h, noise=0.002, n=600):
    view = math.atan2(cy - EYE[1], cx - EYE[0]) + math.pi
    a = view + rng.uniform(-math.pi / 2, math.pi / 2, n)
    p = np.c_[cx + r * np.cos(a), cy + r * np.sin(a), TABLE + rng.uniform(0.005, h, n)]
    rr, t = r * np.sqrt(rng.uniform(0, 1, n // 2)), rng.uniform(0, 2 * math.pi, n // 2)
    top = np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t), np.full(n // 2, TABLE + h)]
    return np.r_[p, top] + rng.normal(0, noise, (len(p) + len(top), 3))


def _box_seen(rng, cx, cy, s, h, yaw, noise=0.002, n=700):
    c, si = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -si], [si, c]])
    pts = [np.c_[rng.uniform(-s / 2, s / 2, (n, 2)) @ R.T + [cx, cy], np.full(n, TABLE + h)]]
    for k in range(4):
        nrm = R @ np.array([[1, 0], [0, 1], [-1, 0], [0, -1]][k], float)
        if nrm @ (EYE[:2] - [cx, cy]) <= 0:
            continue
        u = rng.uniform(-s / 2, s / 2, n)
        face = nrm * s / 2 + np.outer(u, [-nrm[1], nrm[0]])
        pts.append(np.c_[face + [cx, cy], TABLE + rng.uniform(0.005, h, n)])
    p = np.concatenate(pts)
    return p + rng.normal(0, noise, p.shape)


# fit_shape's answers on made-up points before the split (shape, pose, extents, rms)
FIT_BEFORE = {
    "can": ("cylinder", [0.8527313330163319, -0.050311635091746756, 0.8215646877709022, 0.0],
            [0.07040917612615372, 0.07040917612615372, 0.12312937554180448], 0.0022296903594791894),
    "cube": ("box", [0.7972337324052717, 0.10179049697033893, 0.7980387114546631, 0.33161255787892263],
             [0.07804516891912339, 0.07728792746845513, 0.07607742290932615], 0.003379384655157207),
}


def _fits():
    from roplay.perception.eyes import objects

    rng = np.random.default_rng(1222)
    out = {}
    made = (("can", _cyl_front(rng, 0.85, -0.05, 0.033, 0.122)), ("cube", _box_seen(rng, 0.8, 0.1, 0.075, 0.075, 0.3)))
    for name, p in made:
        f = objects.fit_shape(p, TABLE, EYE, edge_px=objects.EDGE_PX, depth_fx=FX, box_edge_px=objects.BOX_EDGE_PX,
                              superquadric=False, rim_edge_px=objects.RIM_EDGE_PX)
        out[name] = (f["shape"], [float(v) for v in f["pose"]], [float(v) for v in f["extents"]], float(f["rms"]))
    return out


def test_fit_shape_answers_as_before():
    got = _fits()
    for name, (shape, pose, extents, rms) in FIT_BEFORE.items():
        g = got[name]
        assert g[0] == shape, (name, g)
        assert g[1] == pytest.approx(pose, abs=1e-9) and g[2] == pytest.approx(extents, abs=1e-9), (name, g)
        assert g[3] == pytest.approx(rms, abs=1e-9), (name, g)


def test_values_set_on_objects_reach_their_readers(monkeypatch):
    from roplay.perception.eyes import objects

    asked = []
    monkeypatch.setattr(objects, "_top_outline", lambda T, cell=0.005: asked.append(len(T)) or ("box", 0.0))
    rng = np.random.default_rng(7)
    f = objects.fit_shape(_box_seen(rng, 0.8, 0.1, 0.075, 0.075, 0.3), TABLE, EYE, depth_fx=FX, superquadric=False)
    assert asked and f["shape"] == "box"  # the outline set on the module is the one fit_shape asked
    # `find` set on the module is the global look_objects calls (the realistic twin swaps it for a look)
    monkeypatch.setattr(objects, "find", lambda *a, **k: [])
    assert objects.look_objects.__globals__["find"] is objects.find


def test_the_small_helpers_answer_as_before():
    from roplay.perception.eyes import objects

    a, b = np.zeros((4, 4), bool), np.zeros((4, 4), bool)
    a[:2], b[1:3] = True, True
    assert objects._iou(a, b) == pytest.approx(4 / 12)
    assert objects._contains(a, a) == pytest.approx(1.0)
    assert objects.sil_width(0.0, 0.096) == pytest.approx(0.1)
    assert objects._footprint_ok((0.02, 0.02), 0.1) and not objects._footprint_ok((0.01, 0.2), 0.1)
    assert objects._footprint_ok((0.01, 0.2), 0.02)  # a pen lying down
    assert objects._words("Please pick up the red can") == ["red", "can"]
    assert objects._noun(["tallest", "one"]) == ("tallest", "") and objects._noun(["red", "can"]) == (None, "red can")
    assert objects._noun(["can", "on", "right"]) == ("right", "can")
    rim = SimpleNamespace(x=1.0, y=0.0, yaw=math.pi / 2, size=(0.4, 0.2, 0.1))
    assert objects.in_bin_rim(rim, 1.05, 0.15) and not objects.in_bin_rim(rim, 1.15, 0.0)
    sq = np.array([[0.0, 0.0], [0.1, 0.0], [0.1, 0.05], [0.0, 0.05]])
    centre, yaw, size = objects._min_rect(sq)
    assert centre == pytest.approx([0.05, 0.025]) and sorted(size) == pytest.approx([0.05, 0.1])
    o = objects.SeenObject("o1", np.zeros((3, 3)), np.zeros((2, 2), bool), [], "box", (0.8, 0.1, 0.8, 0.0),
                           (0.05, 0.05, 0.08), 0.001, 0.9, 0.76)
    ov = objects.ObjectView(SimpleNamespace(regions=[]), [o], None, [])
    assert ov.get("o1") is o and ov.bin is None
    assert objects.Hit("o1", 0.5, "why").far == "" and str(objects.NoWorkSurface()).startswith("I can't see the table")
