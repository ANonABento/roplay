"""The library's read model (roplay/library/view.py): the guard cards and the factory's work in progress, each from its
own loader. Counts are checked against the loaders (not written here), so a new entry on disk needs no test edit.
(The skills: roplay/factory/bench/entries.py, tests/test_factory_bench.py; the objects: tests/test_library_objects.py.)"""

import json

from roplay.library import load_guards
from roplay.library import view


def cols(lib):
    return {c["id"]: c for s in lib["sections"] for c in s["collections"]}


def all_cols():
    return {**cols(view.library()), **{c["id"]: c for c in view.wip()["collections"]}}


def test_sections_are_the_guards_the_rest_is_work_in_progress_and_every_source_loads():
    lib = view.library()
    assert [s["id"] for s in lib["sections"]] == [s.id for s in view.SECTIONS]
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
    from roplay.skills import load_library
    from roplay.vid2sim.tasks import ACTIONS

    c = all_cols()
    assert [x["id"] for x in c["skill_packages"]["cards"]] == list(load_library())
    assert [x["id"] for x in c["guards"]["cards"]] == list(load_guards())
    assert [x["id"] for x in c["video_verbs"]["cards"]] == list(ACTIONS)
    assert c["skill_drafts"]["cards"]
    assert not any(x["subtitle"].endswith(view.DRAFT_SKIP_SUFFIX) for x in c["skill_drafts"]["cards"])


def test_a_source_that_fails_keeps_the_rest(monkeypatch):
    def broken(ctx):
        raise RuntimeError("yaml gone")

    bad = view.Collection("bad", "Bad", "nowhere", "always fails", broken)
    monkeypatch.setattr(view, "WIP", (bad,) + view.WIP)
    c = {x["id"]: x for x in view.wip()["collections"]}
    assert c["bad"]["error"] == "RuntimeError: yaml gone" and c["bad"]["cards"] == []
    assert c["skill_drafts"]["cards"] and c["video_verbs"]["cards"]
