"""The Objects page's read model (roplay/library/objects.py) and its routes: every object once, merged by what the
files themselves say, a mesh's parts served from configs/items only. Counts come from the loaders, not from here."""

import json

import pytest

from roplay.library import objects as O
from roplay.library import load_objects
from roplay.library.view import MEMORY_FILE


def by_id(data=None):
    return {o["id"]: o for o in O.objects(data)["objects"]}


def test_each_object_once_merged_by_what_the_files_say():
    from roplay.sim.mesh_items import ITEMS_DIR
    from roplay.sim.tabletop import KINDS

    objs = by_id()
    cats = load_objects().categories
    assert set(cats) <= set(objs)  # every category is an object
    for k, c in cats.items():  # its mesh and its twin kinds joined it
        kinds = {s["id"] for s in objs[k]["sources"] if s["kind"] == "twin kind"}
        assert kinds == {n for n in c.names if n in KINDS} - {n for k2 in cats if k2 < k for n in cats[k2].names}
        if c.geometry.mesh:
            assert any(s["kind"] == O.MESH for s in objs[k]["sources"]) and O.MESH in objs[k]["chips"]
    meshes = [s["id"] for o in objs.values() for s in o["sources"] if s["kind"] == O.MESH]
    assert sorted(meshes) == sorted(p.parent.name for p in ITEMS_DIR.glob("*/item.yaml"))  # each mesh once
    can = objs["can"]
    assert can["mesh"]["parts"] and can["size_m"] and can["grip"]  # its parts, its size, the pick's grasp rules
    assert O.mesh_file(can["mesh"]["item"], can["mesh"]["parts"][0]).is_file()
    for o in objs.values():  # one way the twin has it, or none when no size is known
        assert not (O.MESH in o["chips"] and O.STAND_IN in o["chips"])
        assert (O.STAND_IN in o["chips"]) == (O.MESH not in o["chips"] and o["shape"] is not None)
    json.dumps(O.objects())


def test_a_mesh_file_is_served_only_from_its_item_folder():
    for bad in (("soda_can_355", "../ycb_mug/item.yaml"), ("..", "items/soda_can_355/parts/body.obj"),
                ("soda_can_355", "item.yaml"), ("nope", "parts/x.obj")):
        with pytest.raises(O.ObjectNotFound):
            O.mesh_file(*bad)


def test_a_remembered_object_with_its_material(tmp_path):
    from roplay.storage.item_memory import ItemMemory, signature

    p = tmp_path.joinpath(*MEMORY_FILE)
    p.parent.mkdir(parents=True)
    mem = ItemMemory(p)
    mem.record_pick(["red can"], signature("cylinder", [0.033, 0.122]), "r:side0", "held")
    got = [o for o in by_id(tmp_path).values() if O.REMEMBERED in o["chips"]]
    assert len(got) == 1 and got[0]["name"] == "red can" and got[0]["memory"]["held"] == 1
    assert not [o for o in by_id().values() if O.REMEMBERED in o["chips"]]


aiohttp = pytest.importorskip("aiohttp")
from test_console_v3 import app, run  # noqa: E402,F401  (the live app fixture)


def test_objects_and_mesh_routes(app):
    from aiohttp.test_utils import TestClient, TestServer

    a, _ = app

    async def go():
        async with TestClient(TestServer(a)) as cl:
            d = await (await cl.get("/library/objects")).json()
            can = next(o for o in d["objects"] if o["id"] == "can")
            r = await cl.get(f"/library/mesh/{can['mesh']['item']}/{can['mesh']['parts'][0]}")
            assert r.status == 200 and (await r.text()).lstrip().startswith(("#", "v ", "o "))
            assert (await cl.get("/library/mesh/soda_can_355/item.yaml")).status == 404
            assert (await cl.get("/library/mesh/soda_can_355/..%2F..%2Fcategories.yaml")).status == 404
            assert (await cl.post("/library/objects")).status == 405
    run(go())
