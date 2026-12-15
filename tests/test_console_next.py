"""The console page: served at / and /next from static/next.html, its build whole in static/, the old pages gone."""

import json
import os
import re
import time

import pytest

aiohttp = pytest.importorskip("aiohttp")
from test_console_v3 import STAMP, app, run, write_look, write_pick  # noqa: E402,F401  (fixtures shared with v3's tests)

STATIC = os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2", "console", "static")


def test_console_page_at_root_and_next(app):
    from aiohttp.test_utils import TestClient, TestServer

    a, _ = app
    built = os.path.isfile(os.path.join(STATIC, "next.html"))

    async def go():
        async with TestClient(TestServer(a)) as cl:
            for path in ("/", "/next"):
                r = await cl.get(path)
                if built:
                    assert r.status == 200 and "next-app-" in await r.text(), path
                else:
                    assert r.status == 404 and "npm run build" in await r.text(), path
            for gone in ("/v2", "/v3", "/replay/index"):  # one console: v2, v3 and the replay server were removed
                assert (await cl.get(gone)).status == 404, gone
    run(go())


def test_build_is_whole():
    """Every file next.html names is in static/ (with its .gz), the page keeps to the console's own routes, and no old
    page's bundle is left in static/."""
    p = os.path.join(STATIC, "next.html")
    if not os.path.isfile(p):
        pytest.skip("console not built")
    html = open(p).read()
    names = re.findall(r"/static/(next-[\w.-]+)", html)
    assert any(n.endswith(".js") for n in names) and any(n.endswith(".css") for n in names)
    for n in names:
        assert os.path.isfile(os.path.join(STATIC, n)) and os.path.isfile(os.path.join(STATIC, n + ".gz")), n
    js = open(os.path.join(STATIC, next(n for n in names if n.endswith(".js")))).read()
    for route in ("/ws", "/feed", "/v3/ws", "/v3/rig"):
        assert route in js, route
    assert "/replay/" not in js  # (the world still reads a pick's trajectory from /runs)
    # lazily loaded pages are their own chunks, all present; since r3 a chunk may be named only by another chunk (three.js
    # in robot3d, loaded by Live / the previews): follow the names from chunk to chunk
    chunks, todo = set(), set(re.findall(r"next-[\w-]+\.js", js))
    while todo:
        n = todo.pop()
        if n in chunks:
            continue
        assert os.path.isfile(os.path.join(STATIC, n)), n
        chunks.add(n)
        todo |= set(re.findall(r"next-[\w-]+\.js", open(os.path.join(STATIC, n)).read())) - chunks
    left = [f for f in os.listdir(STATIC) if f.startswith(("v2", "v3")) or (f.startswith("next-") and f.endswith(".js")
            and f not in chunks and f not in names)]
    assert not left, left
