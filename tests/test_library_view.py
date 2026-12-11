"""The factory's work in progress as cards (roplay/library/view.py), each collection from its own loader. Counts are
checked against the loaders (not written here), so a new entry on disk needs no test edit. (The Library's pages: the
skills tests/test_factory_bench.py, the objects tests/test_library_objects.py, the safety tests/test_library_safety.py.)"""

import json

from roplay.library import view


def test_work_in_progress_is_drafts_packages_and_video_verbs_and_every_source_loads():
    from roplay.skills import load_library
    from roplay.vid2sim.tasks import ACTIONS

    c = {x["id"]: x for x in view.wip()["collections"]}
    assert list(c) == ["skill_drafts", "skill_packages", "video_verbs"]
    for col in c.values():
        assert col["error"] is None, (col["id"], col["error"])
        assert col["source"] and col["note"]
        ids = [x["id"] for x in col["cards"]]
        assert len(ids) == len(set(ids)), col["id"]
        for x in col["cards"]:
            assert set(x) == {"id", "title", "subtitle", "tags", "shape", "mem", "blocks", "refs"}
    assert [x["id"] for x in c["skill_packages"]["cards"]] == list(load_library())
    assert [x["id"] for x in c["video_verbs"]["cards"]] == list(ACTIONS)
    assert c["skill_drafts"]["cards"]
    assert not any(x["subtitle"].endswith(view.DRAFT_SKIP_SUFFIX) for x in c["skill_drafts"]["cards"])
    json.dumps(view.wip())  # all of it goes over the wire


def test_a_source_that_fails_keeps_the_rest(monkeypatch):
    def broken(ctx):
        raise RuntimeError("yaml gone")

    bad = view.Collection("bad", "Bad", "nowhere", "always fails", broken)
    monkeypatch.setattr(view, "WIP", (bad,) + view.WIP)
    c = {x["id"]: x for x in view.wip()["collections"]}
    assert c["bad"]["error"] == "RuntimeError: yaml gone" and c["bad"]["cards"] == []
    assert c["skill_drafts"]["cards"] and c["video_verbs"]["cards"]
