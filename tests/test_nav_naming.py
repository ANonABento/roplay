"""Landmark naming (naming.py, ROPLAY_LOOK_NAMING): the flag, the words competing for a region, the class geometry,
two labels on one footprint, the VLM's answer read and acted on, and the flag off leaving the look as it was."""

import numpy as np
import pytest

from roplay.runtime.navigation import naming as nm
from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS, Detection
from roplay.runtime.navigation.landmarks import Entry, LandmarkMap, LandmarkRig, LandmarkStore, Suggestion


def _box(x0, y0, x1, y1, shape=(400, 640)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_config_off_by_default_and_layers():
    assert nm.config({}) is None and nm.config({nm.NAMING_ENV: "0"}) is None
    full = nm.config({nm.NAMING_ENV: "1"})
    assert full.vocab and full.geometry and full.vlm
    part = nm.config({nm.NAMING_ENV: "vocab,geometry"})
    assert part.vocab and part.geometry and not part.vlm
    assert full.words(LANDMARKS)[: len(LANDMARKS)] == tuple(LANDMARKS)
    assert set(nm.DISTRACTORS) <= set(full.words(LANDMARKS))


def test_flag_off_keeps_the_old_words_and_map(monkeypatch):
    monkeypatch.delenv(nm.NAMING_ENV, raising=False)
    rig = LandmarkRig(lambda *a: None, None, None, LANDMARKS + ITEM_WORDS, mode="on_request")
    assert rig.naming is None and rig.lmap.naming is None and rig.words == tuple(LANDMARKS + ITEM_WORDS)
    monkeypatch.setenv(nm.NAMING_ENV, "1")
    on = LandmarkRig(lambda *a: None, None, None, LANDMARKS + ITEM_WORDS, mode="on_request")
    assert on.naming is not None and "cabinet" in on.words and "cabinet" not in on.lmap.words


def test_cabinet_beats_door_on_its_region_and_is_dropped():
    """12-21 look 02: door 0.83 inside cabinet 0.91 (the cabinet's mask 2x the door's): the cabinet wins, and a
    distractor's region never goes on."""
    door = Detection("door", _box(170, 25, 250, 182), 0.83)
    cab = Detection("cabinet", _box(127, 7, 253, 191), 0.91)
    table = Detection("table", _box(400, 80, 600, 230), 0.9)
    can = Detection("soda can", _box(450, 60, 460, 80), 0.8, "item")
    out = nm.compete([door, cab, table, can], LANDMARKS)
    assert [d.label for d in out] == ["table", "soda can"]


def test_a_wall_round_a_door_does_not_compete_and_the_better_word_wins():
    door = Detection("door", _box(300, 50, 360, 250), 0.6)
    wall = Detection("cabinet", _box(0, 0, 640, 300), 0.9)  # 16x the door's area: not the same thing
    assert [d.label for d in nm.compete([door, wall], LANDMARKS)] == ["door"]
    conv = Detection("conveyor belt", _box(100, 100, 550, 140), 0.84)
    tab = Detection("table", _box(100, 100, 550, 200), 0.61)  # the frame + legs too: 2.5x, covers it
    assert [d.label for d in nm.compete([tab, conv], LANDMARKS)] == ["conveyor belt"]


def test_geometry_rules():
    # the fire-extinguisher cabinet called a door: 0.2 m wide
    assert not nm.geometry_ok("door", 0.2, 0.2, 1.16, 1.11, 0.23, True)[0]
    assert nm.geometry_ok("door", 0.83, 1.97, 1.25, 1.19, 0.17, True)[0]  # (an open doorway can look like this)
    # a table needs a flat top at table height
    assert nm.geometry_ok("table", 0.8, 1.3, 0.84, 0.77, 0.6, True)[0]
    assert not nm.geometry_ok("table", 0.8, 1.3, 1.6, 1.4, 0.6, True)[0]
    assert not nm.geometry_ok("conveyor belt", 0.6, 2.4, 1.2, 0.75, 0.1, True)[0]
    # far away the depth can't judge
    assert nm.geometry_ok("table", 0.6, 1.9, 0.76, 0.44, 0.5, False, range_m=5.2)[0]
    assert not nm.geometry_ok("bin", 0.8, 1.6, 0.9, 0.9, 0.5, True)[0]


def test_top_level_finds_the_table_top():
    rng = np.random.default_rng(0)
    z = np.r_[rng.normal(0.76, 0.01, 800), rng.uniform(0.05, 0.75, 200)]  # the top + legs
    lvl, flat = nm.top_level(z)
    assert abs(lvl - 0.76) < 0.03 and flat > 0.6
    lvl2, flat2 = nm.top_level(rng.uniform(0.05, 1.8, 1000))  # a wall / panel: no level
    assert flat2 < 0.2


def _entry(eid, label, cells, hits, score=0.8):
    e = Entry(eid, label)
    for c in cells:
        e.counts[c] = hits
    e.hits, e.score = hits, score
    return e


def test_two_labels_on_one_footprint_merge_to_the_better_supported():
    cells = [(i, j) for i in range(10) for j in range(4)]
    conv, tab = _entry(0, "conveyor belt", cells, 4), _entry(1, "table", cells[:30], 3)
    shelf = _entry(2, "shelf", [(50 + i, 0) for i in range(5)], 2)
    kept = nm.merge_labels([conv, tab, shelf])
    assert [e.label for e in kept] == ["conveyor belt", "shelf"]


def test_named_map_merges_and_checks_geometry():
    lm = LandmarkMap(naming=nm.Naming(vlm=False))
    cells = [(i, j) for i in range(40) for j in range(12)]
    conv, tab = _entry(0, "conveyor belt", cells, 4), _entry(1, "table", cells, 3)
    for e in (conv, tab):
        e.tops = [(0.75, 0.9)] * e.hits
        e.looks_from = [(0.0, -1.0)]
    door = _entry(2, "door", [(20, 30), (21, 30), (20, 31), (21, 31)], 2)  # 0.1 m wide
    door.tops, door.looks_from = [(1.1, 0.2)] * 2, [(0.0, 0.0)]
    lm.entries = [conv, tab, door]
    got = lm.suggestions()
    assert [s.label for s in got] == ["conveyor belt"]
    assert {d["label"] for d in lm.dropped} == {"table", "door"}


def test_parse_answer():
    assert nm.parse_answer('```json\n{"class": "conveyor belt", "name": "metal conveyor belt"}\n```', LANDMARKS) == \
        ("conveyor belt", "metal conveyor belt")
    assert nm.parse_answer('{"class": "other", "name": "dark curtain"}', LANDMARKS) == ("none", "dark curtain")
    assert nm.parse_answer('{"class": "a wire shelf", "name": "black wire shelf"}', LANDMARKS)[0] == "shelf"
    assert nm.parse_answer("I think it's a table", LANDMARKS) == (None, "")


class _Namer:
    def __init__(self, answers):
        self.answers = list(answers)

    def ask(self, crop, classes):
        return (*self.answers.pop(0), 0.9)


def _s(eid, label, x=0.0, y=0.0):
    return Suggestion(eid, label, x, y, 0.0, 0.6, 1.2, (x - 1, y, 0.0), 3, 0, 0.8)


def test_second_opinion_names_drops_and_relabels():
    crop = np.zeros((10, 10, 3), np.uint8)
    cells = [(i, j) for i in range(10) for j in range(4)]
    ents = {0: _entry(0, "shelf", [(100, 100), (101, 100), (100, 101)], 3), 1: _entry(1, "door", [(0, 50)], 2),
            2: _entry(2, "conveyor belt", cells, 4), 3: _entry(3, "table", cells, 3)}
    for e in ents.values():
        e.crop = crop
    ents[3].tops = [(0.75, 0.9)] * 3
    sugg = [_s(0, "shelf"), _s(1, "door"), _s(2, "conveyor belt"), _s(3, "table")]
    namer = _Namer([("shelf", "black wire shelf"), ("none", "metal box"), ("conveyor belt", "conveyor"),
                    ("conveyor belt", "conveyor")])
    out = nm.name_suggestions(sugg, ents, namer, LANDMARKS, nm.Naming())
    assert [(s.label, s.name) for s in out] == [("shelf", "black wire shelf"), ("conveyor belt", "conveyor")]


def test_no_answer_keeps_the_old_naming_and_store_uses_the_name(tmp_path):
    ents = {0: _entry(0, "table", [(0, 0)], 3)}
    ents[0].crop = np.zeros((4, 4, 3), np.uint8)
    out = nm.name_suggestions([_s(0, "table")], ents, _Namer([(None, "")]), LANDMARKS)
    assert out[0].label == "table" and out[0].name == ""
    st = LandmarkStore("m", tmp_path)
    a, b = _s(0, "table", 0, 0), _s(1, "table", 5, 5)
    a.name, b.name = "white desk", "white desk"
    items = st.update([a, b, _s(2, "shelf", 9, 9)])
    assert [o["name"] for o in items] == ["white desk", "white desk 2", "shelf"]
    assert "vlm" not in items[2]


def test_crop_never_fails_a_look():
    assert nm.crop_of(np.zeros((8, 8, 3), np.uint8), _box(10, 10, 50, 50))[0] is None
    c, q = nm.crop_of(np.zeros((400, 640, 3), np.uint8), _box(0, 10, 50, 60))
    assert c is not None and q > 0


def test_chat_namer_url_forms():
    assert nm.ChatNamer("http://h:1").url == "http://h:1/v1/chat/completions"
    assert nm.ChatNamer("http://h:1/v1").url == "http://h:1/v1/chat/completions"
    assert nm.ChatNamer("http://h:1/v1/chat/completions/").url == "http://h:1/v1/chat/completions"


def test_twin_detector_unchanged_without_distractor_words():
    """The twin detector's draws are the old ones when no distractor word is asked (the flag off), and asking one
    leaves the others' draws as they were (paired benches)."""
    pytest.importorskip("mujoco")
    from roplay.runtime.navigation.detect import TwinDetector
    from roplay.runtime.navigation.house_twin import HouseSim
    from roplay.sim import gl

    if not gl.available(30.0):
        pytest.skip(f"no offscreen rendering: {gl.why()}")
    sim = HouseSim(seed=0)
    try:
        view = sim.look((6.6, -0.4, -1.5), 0.0, -0.1)  # the cabinet in view
        a = TwinDetector(sim.labels, seed=3).detect(view, LANDMARKS)
        b = TwinDetector(sim.labels, seed=3).detect(view, tuple(LANDMARKS) + nm.DISTRACTORS)
        old = [(d.label, round(d.score, 6)) for d in a]
        new = [(d.label, round(d.score, 6)) for d in b if d.label not in nm.DISTRACTORS]
        assert old == new
    finally:
        sim.close()
