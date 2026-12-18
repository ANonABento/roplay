"""nav-simbench: the room generator (reproducible, the rules it promises) and the language -> place resolver. No sim
(the bench itself: scripts/nav_simbench.py --quick)."""

from __future__ import annotations

import math

import pytest

from roplay.runtime.navigation import place_words
from roplay.runtime.navigation.places import PlaceMap
from roplay.runtime.navigation.simbench_rooms import (DOOR_W, LOW_BOX_H, STATIONS, Occ, procedural, scenario,
                                                      shortest_path_m)


@pytest.mark.parametrize("seed", [0, 1, 2, 5])
def test_procedural_rules(seed):
    sc = procedural(seed)
    assert set(sc.stations) == set(STATIONS)
    for d in sc.doors:
        assert DOOR_W[0] - 1e-9 <= d.width <= DOOR_W[1] + 1e-9
    lows = [s for s in sc.house.solids if s.kind == "clutter_low"]
    assert lows and all(LOW_BOX_H[0] <= s.z1 <= LOW_BOX_H[1] for s in lows)
    occ = Occ(sc.house, skip=lambda s: s.kind == "person")
    for st in sc.stations.values():  # every stand pose: free footprint, reachable from home
        assert sc.house.footprint_clearance(st.stand) > 0.0
        assert math.isfinite(shortest_path_m(sc.house, sc.house.home, st.stand, occ=occ))


def test_procedural_reproducible():
    a, b = procedural(3), procedural(3)
    assert a.summary() == b.summary()
    assert [(s.name, s.x, s.y) for s in a.house.solids] == [(s.name, s.x, s.y) for s in b.house.solids]
    assert procedural(4).summary() != a.summary()


def test_procthor_import_if_downloaded(tmp_path):
    from pathlib import Path

    d = Path(__file__).resolve().parents[1] / "data" / "procthor10k"
    if not (d / "val.jsonl.gz").exists():
        pytest.skip("ProcTHOR-10k not downloaded (data/procthor10k: see docs/research/nav_simbench.md)")
    sc = scenario("procthor", 0, d, cache_dir=tmp_path)
    assert set(sc.stations) == set(STATIONS) and sc.source == "procthor"
    again = scenario("procthor", 0, d, cache_dir=tmp_path)  # (from the cache)
    assert again.summary() == sc.summary()


def _map():
    pm = PlaceMap("t", None)
    pm.teach("conveyor belt", (1.5, 2.6, 1.57), kind="station")
    pm.teach("shelf", (3.9, -1.5, 0.0), kind="station")
    pm.teach("table", (1.3, -0.6, 0.0), kind="station")
    return pm


@pytest.mark.parametrize("said,want", [
    ("go to the conveyor belt", "conveyor belt"), ("take me to the assembly line", "conveyor belt"),
    ("could you please head over to the belt, thanks", "conveyor belt"), ("go to the convair belt", "conveyor belt"),
    ("go to the shelves", "shelf"), ("drive over to the wire rack", "shelf"), ("go to the desk", "table"),
    ("take me to the workbench", "table"), ("go to the fridge", None)])
def test_resolve_paraphrases(said, want):
    r = place_words.resolve(said, _map())
    assert (r.label if r.place is not None else None) == want


def test_resolve_two_of_a_kind():
    pm = _map()
    pm.teach("table 2", (4.6, 0.4, 0.0), kind="station")
    lms = [{"label": "shelf", "x": 4.7, "y": -1.5, "status": "accepted", "stand": (3.9, -1.5, 0.0)},
           {"label": "conveyor belt", "x": 1.5, "y": 3.2, "status": "accepted", "stand": (1.5, 2.6, 1.57)}]
    assert place_words.resolve("go to the table", pm, lms).how == "ask"
    assert place_words.resolve("go to the table near the shelf", pm, lms).place.name == "table 2"
    assert place_words.resolve("go to the nearest table", pm, lms, (0.0, 0.0)).place.name == "table"
    # the evidence: one seen in 6 of 6 looks, the other (a mislabel) in 2 of 8 -> the first, to be checked
    lms2 = lms + [{"name": "table", "label": "table", "hits": 2, "misses": 6, "stand": (1.3, -0.6, 0.0)},
                  {"name": "table 2", "label": "table", "hits": 6, "misses": 0, "stand": (4.6, 0.4, 0.0)}]
    r = place_words.resolve("go to the table", pm, lms2)
    assert r.place.name == "table 2" and r.how == "evidence" and r.check


def test_resolve_from_memory_when_not_a_place():
    lms = [{"label": "bin", "x": -1.0, "y": 2.0, "status": "suggested", "stand": (-0.4, 2.0, 3.14)}]
    r = place_words.resolve("take me to the trash can", _map(), lms)
    assert r.how == "memory" and r.check and r.place.pose[0] == pytest.approx(-0.4)
