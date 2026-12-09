"""Console "next" (the merged app, at / since 12-09 and at /next): the page route next to /v2 and /v3, its build in static/,
and the replay server's session clock (/replay/session, /replay/world) that drives its Replay page."""

import json
import os
import re
import time

import pytest

aiohttp = pytest.importorskip("aiohttp")
from test_console_v3 import STAMP, app, run, write_look, write_pick  # noqa: E402,F401  (fixtures shared with v3's tests)

STATIC = os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2", "console", "static")


def test_next_route_beside_v2_and_v3(app):
    from aiohttp.test_utils import TestClient, TestServer

    a, _ = app

    async def go():
        async with TestClient(TestServer(a)) as cl:
            r = await cl.get("/next")
            if os.path.isfile(os.path.join(STATIC, "next.html")):
                assert r.status == 200 and "next-app-" in await r.text()
            else:
                assert r.status == 404 and "build:next" in await r.text()
            # since 12-09 / is next (when built); v2 stays at /v2, v3 at /v3
            r = await cl.get("/")
            assert r.status == 200 and ("next-app-" if os.path.isfile(os.path.join(STATIC, "next.html")) else "v2-app-") in await r.text()
            r = await cl.get("/v2")
            assert r.status == 200 and "v2-app-" in await r.text()
            r = await cl.get("/v3")
            assert r.status == 200 and "v3-app-" in await r.text()
    run(go())


def test_next_build_is_whole():
    """Every file next.html names is in static/ (with its .gz), and the page keeps to the console's own routes."""
    p = os.path.join(STATIC, "next.html")
    if not os.path.isfile(p):
        pytest.skip("next not built")
    html = open(p).read()
    names = re.findall(r"/static/(next-[\w.-]+)", html)
    assert any(n.endswith(".js") for n in names) and any(n.endswith(".css") for n in names)
    for n in names:
        assert os.path.isfile(os.path.join(STATIC, n)) and os.path.isfile(os.path.join(STATIC, n + ".gz")), n
    js = open(os.path.join(STATIC, next(n for n in names if n.endswith(".js")))).read()
    for route in ("/ws", "/feed", "/v3/ws", "/v3/rig", "/replay/session", "/replay/world"):
        assert route in js, route
    # lazily loaded pages are their own chunks, all present
    for n in set(re.findall(r"next-[\w-]+\.js", js)):
        assert os.path.isfile(os.path.join(STATIC, n)), n


def _write_session(data):
    """A recorded voice session (a4) over the look (10:16:00) and a later look (10:17:30), its voice log, a pick inside."""
    write_look(data)
    write_look(data, "20261208_101730")
    write_pick(data)  # a4/picks/20261208_101650_obj_3.json
    (data / "a4" / "20261208_101620_live_real.json").write_text(json.dumps({
        "t": "2026-12-08 10:16:20", "wall_s": 120, "persona": "rookie", "real": True, "live": False,
        "turns": [{"heard": "put the white cube in the bin"}], "rehearsals": [{"item": "obj_3", "ok": True}],
        "safety_now": {"commands_checked": 120, "top_speed_rad_s": 0.21, "speed_cap_rad_s": 0.3, "violations": []}}))
    logs = data / "logs"
    logs.mkdir()
    (logs / "live_20261208_101615.log").write_text("\n".join([
        "2026-12-08 10:10:00,000 [voice] stt       100 ms backend='w' text='long before the session'",
        "2026-12-08 10:16:30,100 [voice] stt       900 ms backend='whisper' audio_s=2 wall_s=2 lag_s=0.5 text='put the white cube in the bin'",
        "2026-12-08 10:16:31,000 [voice] respond  llm 800 ms text='On it!'",
        "Traceback (most recent call last):",
        "2026-12-08 10:18:00,000 [voice] stt       700 ms backend='whisper' text='thanks'",
        "2026-12-08 10:30:00,000 [voice] stt       700 ms backend='whisper' text='after the session'",
        "2026-12-08 10:18:10,000 session written /data/roplay/a4/20261208_101620_live_real.json"]) + "\n")


def test_replay_session_timeline(tmp_path):
    from roplay.runtime.g2.console.replay import session_timeline, stamp_epoch

    data = tmp_path / "data"
    data.mkdir()
    _write_session(data)
    x = session_timeline(str(data), "a4/20261208_101620_live_real.json")
    t0 = stamp_epoch("20261208_101620")
    assert x["kind"] == "voice" and x["t0"] == t0 and x["t1"] == t0 + 120
    texts = [ln["msg"] for ln in x["lines"]]
    assert not any("long before" in m or "after the session" in m for m in texts)  # only the session's window
    assert any("put the white cube" in m for m in texts) and any("thanks" in m for m in texts)
    assert texts[texts.index(next(m for m in texts if "On it" in m)) + 1].startswith("Traceback")  # undated: with its line
    # the look before it started and those inside; the pick inside
    assert [lk["stamp"] for lk in x["looks"]] == [STAMP, "20261208_101730"]
    assert [p["name"] for p in x["picks"]] == ["a4/picks/20261208_101650_obj_3.json"] and x["picks"][0]["ok"] is True
    assert x["persona"] == "rookie" and x["real"] is True
    # times are the stamps read as local time, as the log lines' are
    assert x["looks"][1]["at"] == time.mktime(time.strptime("20261208_101730", "%Y%m%d_%H%M%S"))


def test_replay_world_at_a_time(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer

    from roplay.runtime.g2.console.replay import make_replay_app, stamp_epoch

    data = tmp_path / "data"
    data.mkdir()
    _write_session(data)
    name = "a4/20261208_101620_live_real.json"

    async def go():
        async with TestClient(TestServer(make_replay_app(str(data)))) as cl:
            r = await cl.get("/replay/session", params={"name": name})
            assert r.status == 200 and (await r.json())["kind"] == "voice"
            w = await (await cl.get("/replay/world", params={"name": name, "at": stamp_epoch("20261208_101640")})).json()
            assert w["t"] == "world" and w["look"]["stamp"] == STAMP and w["pick"] is None  # the pick comes at 10:16:50
            assert w["session"]["safety"]["commands_checked"] == 120
            w = await (await cl.get("/replay/world", params={"name": name, "at": stamp_epoch("20261208_101700")})).json()
            assert w["pick"]["name"] == "a4/picks/20261208_101650_obj_3.json" and w["pick"]["look"] == STAMP
            w = await (await cl.get("/replay/world", params={"name": name, "at": stamp_epoch("20261208_101800")})).json()
            assert w["look"]["stamp"] == "20261208_101730" and w["look"]["mtime"] == stamp_epoch("20261208_101730")
            assert (await cl.get("/replay/world", params={"name": name, "at": "x"})).status == 400
            assert (await cl.get("/replay/world", params={"name": "../etc/passwd", "at": 1})).status == 404
            assert (await cl.get("/replay/session", params={"name": "a4/nope.json"})).status == 404
            # the v3 look the world names is there too (the page loads it as on a live console)
            assert (await cl.get(f"/v3/look/{STAMP}")).status == 200
            assert (await cl.get("/next")).status in (200, 404)
    run(go())


def test_root_is_next_unless_switched_back(app, monkeypatch):
    """/ is the merged console (12-09: one console); ROPLAY_CONSOLE_ROOT=v2 puts v2 back at /. v2 stays at /v2 either way."""
    from aiohttp.test_utils import TestClient, TestServer

    if not os.path.isfile(os.path.join(STATIC, "next.html")):
        pytest.skip("next not built")
    a, _ = app

    async def go():
        async with TestClient(TestServer(a)) as cl:
            for env, want in (("next", "next-app-"), ("v2", "v2-app-")):  # (the old switch's value still means next)
                monkeypatch.setenv("ROPLAY_CONSOLE_ROOT", env)
                assert want in await (await cl.get("/")).text(), env
                assert "v2-app-" in await (await cl.get("/v2")).text()
    run(go())
