"""The library's read model (roplay/library/view.py): items and guards as cards, and the factory's work in progress,
each from its own loader. Counts are checked against the loaders (not written here), so a new entry on disk needs no
test edit. (The skills themselves: roplay/factory/bench/entries.py, tests/test_factory_bench.py.)"""

import json

from roplay.library import load_guards, load_objects
from roplay.library import view
from roplay.viz import blocks


def cols(lib):
    return {c["id"]: c for s in lib["sections"] for c in s["collections"]}


def all_cols():
    return {**cols(view.library()), **{c["id"]: c for c in view.wip()["collections"]}}


def test_sections_are_items_and_guards_the_rest_is_work_in_progress_and_every_source_loads():
    lib = view.library()
    assert [s["id"] for s in lib["sections"]] == ["items", "guards"]
    assert [c["id"] for c in view.wip()["collections"]] == ["skill_drafts", "skill_packages", "video_verbs"]
    for c in all_cols().values():
        assert c["error"] is None, (c["id"], c["error"])
        assert c["source"] and c["note"]
        ids = [x["id"] for x in c["cards"]]
        assert len(ids) == len(set(ids)), c["id"]
        for x in c["cards"]:
            assert set(x) == {"id", "title", "subtitle", "tags", "shape", "mem", "blocks", "refs"}
    json.dumps(lib), json.dumps(view.wip())  # all of it goes over the wire


def test_cards_come_from_the_sources_own_loaders():
    from roplay.sim.mesh_items import ITEMS_DIR
    from roplay.sim.tabletop import KINDS
    from roplay.skills import load_library
    from roplay.vid2sim.tasks import ACTIONS

    c = all_cols()
    objs = load_objects()
    assert [x["id"] for x in c["categories"]["cards"]] == list(objs.categories)
    assert [x["id"] for x in c["materials"]["cards"]] == list(objs.materials)
    assert [x["id"] for x in c["mesh_items"]["cards"]] == sorted(p.parent.name for p in ITEMS_DIR.glob("*/item.yaml"))
    assert [x["id"] for x in c["twin_kinds"]["cards"]] == list(KINDS.keys())
    assert [x["id"] for x in c["skill_packages"]["cards"]] == list(load_library())
    assert [x["id"] for x in c["guards"]["cards"]] == list(load_guards())
    assert [x["id"] for x in c["video_verbs"]["cards"]] == list(ACTIONS)
    assert c["typical"]["cards"] and c["skill_drafts"]["cards"]
    assert not any(x["subtitle"].endswith(view.DRAFT_SKIP_SUFFIX) for x in c["skill_drafts"]["cards"])


def test_an_item_card_has_its_shape_physics_and_links():
    c = cols(view.library())
    can = next(x for x in c["categories"]["cards"] if x["id"] == "can")
    cat = load_objects().categories["can"]
    assert can["shape"] == blocks.shape(cat.geometry.primitive, cat.geometry.nominal_dims)
    phys = dict(can["blocks"][0]["rows"])
    assert cat.mass_kg.provenance in phys["mass"] and "kg" in phys["mass"]
    assert {"collection": "twin_kinds", "id": "can"} in can["refs"]
    ids = {k: {x["id"] for x in v["cards"]} for k, v in c.items()}
    for col in c.values():  # every link lands on a card that exists
        for x in col["cards"]:
            for r in x["refs"]:
                assert r["id"] in ids[r["collection"]], (x["id"], r)


def test_item_memory_is_read_from_the_data_folder_and_is_empty_without_one(tmp_path):
    from roplay.storage.item_memory import ItemMemory, signature

    assert cols(view.library())["memory"]["cards"] == []
    assert cols(view.library(tmp_path))["memory"]["cards"] == []
    p = tmp_path.joinpath(*view.MEMORY_FILE)
    p.parent.mkdir(parents=True)
    mem = ItemMemory(p)
    mem.record_pick(["red can"], signature("cylinder", [0.033, 0.122]), "r:side0", "held")
    cards = cols(view.library(tmp_path))["memory"]["cards"]
    assert len(cards) == 1 and cards[0]["title"] == "red can"
    assert cards[0]["mem"]["grasps"] == 1 and cards[0]["mem"]["held"] == 1


def test_a_source_that_fails_keeps_the_rest(monkeypatch):
    def broken(ctx):
        raise RuntimeError("yaml gone")

    first = view.SECTIONS[0]
    bad = view.Collection("bad", "Bad", "nowhere", "always fails", broken)
    monkeypatch.setattr(view, "SECTIONS", (view.Section(first.id, first.title, (bad,) + first.collections),) + view.SECTIONS[1:])
    c = cols(view.library())
    assert c["bad"]["error"] == "RuntimeError: yaml gone" and c["bad"]["cards"] == []
    assert c["categories"]["cards"] and c["guards"]["cards"]
