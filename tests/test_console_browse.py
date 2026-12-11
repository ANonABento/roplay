"""The console's browse routes (roplay/runtime/g2/console/browse.py): the factory's jobs and work in progress and the
library's safety over HTTP, on the console server. GET only; the routes never touch the motion gate."""

import pytest

aiohttp = pytest.importorskip("aiohttp")
from test_console_v3 import app, run  # noqa: E402,F401  (the live app fixture shared with v3's tests)
from test_factory_view import PNG, REAL, spec  # noqa: E402

from roplay.factory import Runner, create_job  # noqa: E402
from roplay.factory import view  # noqa: E402
from roplay.library import load_guards  # noqa: E402
from roplay.library import view as lview  # noqa: E402
from roplay.runtime.g2.console import browse  # noqa: E402


@pytest.fixture
def factory(tmp_path, monkeypatch):
    root = tmp_path / "factory"
    monkeypatch.setenv("ROPLAY_FACTORY_ROOT", str(root))
    monkeypatch.setattr(view, "IMPL_PREFIXES", view.IMPL_PREFIXES + ("test_factory_view:",))
    job = create_job(spec(), root=root, job_id="j1")
    Runner(job, stages=REAL).run()
    return job


async def _browse(cl, job):
    r = await cl.get("/factory/jobs")
    assert r.status == 200 and r.headers["Cache-Control"] == "no-store"
    jobs = (await r.json())["jobs"]
    assert [j["job_id"] for j in jobs] == ["j1"] and jobs[0]["state"] == "done"
    d = await (await cl.get("/factory/job/j1")).json()
    assert d["links"] == browse.job_links("j1") and len(d["stages"]) == len(view.STAGE_ORDER)
    img = next(b for b in d["stages"][1]["blocks"] if b["kind"] == "image")
    r = await cl.get(d["links"][img["ref"]["type"]] + img["ref"]["path"])  # the page builds a file's URL this way
    assert r.status == 200 and await r.read() == PNG and r.content_type == "image/png"
    assert (await cl.get("/factory/job/j1/file/spec.json")).status == 200
    for bad in ("/factory/job/nope", "/factory/job/j1/file/nope.png", "/factory/job/j1/file/..%2F..%2Fsecret",
                "/factory/job/j1/preview/evidence/nope", "/factory/job/..%2Fj1"):
        assert (await cl.get(bad)).status == 404, bad
    for path in ("/factory/jobs", "/factory/job/j1", "/factory/wip", "/library/safety"):  # read-only: nothing to post to
        assert (await cl.post(path)).status == 405, path
    safety = await (await cl.get("/library/safety")).json()
    assert safety["limits"] and [g["id"] for g in safety["guards"]] == list(load_guards())
    assert (await cl.get("/library")).status == 404  # the card sections are gone: Skills, Objects and Safety read their own
    wip = await (await cl.get("/factory/wip")).json()
    assert [c["id"] for c in wip["collections"]] == [c.id for c in lview.WIP]


def test_browse_routes_on_the_live_server_leave_the_gate_alone(app, factory, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    from roplay.runtime.g2 import motion_gate

    a, _ = app
    beats = []
    monkeypatch.setattr(motion_gate, "heartbeat", lambda *x, **k: beats.append(1))

    async def go():
        async with TestClient(TestServer(a)) as cl:
            before = motion_gate.state()
            await _browse(cl, factory)
            assert beats == []  # browsing is not a heartbeat: only a page's safety socket sends those
            assert motion_gate.state() == before
    run(go())


def test_preview_route_builds_a_block(app, factory, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    monkeypatch.setattr(view, "PREVIEWS", (view.Preview("arrays", "arrays.npz", "Arrays", "test_factory_view:build_preview"),))
    a, _ = app

    async def go():
        async with TestClient(TestServer(a)) as cl:
            d = await (await cl.get("/factory/job/j1")).json()
            lazy = d["stages"][1]["blocks"][0]
            assert lazy["kind"] == "lazy"
            b = await (await cl.get(d["links"][lazy["ref"]["type"]] + lazy["ref"]["path"])).json()
            assert b["kind"] == "kv" and b["title"] == "Arrays"
    run(go())
