"""console/server.py is split into modules beside it (common, health, pages, loops, setup_cmds, session, homing, views,
looks, commands). This pins what the split must keep, as it was in the one-file server.py (0c7d7ad4): every module-level
name still importable from server, every Console method, every route, and STATIC's readers staying in server.py."""

from __future__ import annotations

import inspect
import os

NAMES = [  # server.py's module-level names before the split (imports included: tests reach e.g. server.subprocess)
    "ARM_SCENARIOS", "ARM_SETS", "Any", "BRAIN_NAMES", "CONTACT_INFO", "CPUS", "Client", "Console", "DRIVE_CMD",
    "Dict", "EDGE_DIR", "EDGE_LLM", "ENDPOINTS", "ERROR", "FEED_CMD", "FeedLink", "Flow", "G2", "HERE",
    "HOME_CHECK_TIMEOUT_S", "HOME_CMD", "HOME_GO_TIMEOUT_S", "HOME_SCENE_MAX_AGE_S", "Health", "ID", "LIVE_SH",
    "LOCAL_HOSTS", "LOOK_NOW_PHRASE", "LOOK_NOW_TIMEOUT_S", "List", "NAV_DEFAULT", "NAV_MODES", "NAV_SPEEDS",
    "NAV_SPEED_ENV", "NEXT_PLAY", "NEXT_SESSION", "NOW", "NavLimits", "Optional", "Outbox", "PAGE_QUIET_S", "READY",
    "READY_PLANS", "ROOT", "SETTINGS", "SETTING_INFO", "SPEEDS", "SPEED_SCENARIOS", "STARTING", "START_TIMEOUT_S",
    "STATIC", "Tuple", "VOICE_ARGS", "VOICE_STEPS", "WSMsgType", "_BUNDLE", "_model", "_model_spec", "annotations",
    "argparse", "asyncio", "bundle_id", "collections", "events", "factorydesk", "faultdesk", "file_tail", "g2math",
    "gate_msg", "hbwatch", "helper_may_beat", "hold_path", "json", "log", "logging", "main", "make_app", "math",
    "model_name", "motion_gate", "nav_link", "navdesk", "origin_ok", "os", "personas", "rampmod", "resource",
    "run_history", "scenarios", "skillview", "st", "subprocess", "taskdesk", "time", "urllib", "urlsplit",
    "voicelog", "warm", "web",
]
METHODS = [  # Console's own attributes before the split
    "__init__", "_look_detail", "_look_path", "_look_said", "_looks_rows", "abort_start", "arm_loop", "background",
    "boot_gate", "boot_id", "command", "crash_reason", "drive", "drive_home", "drop_client", "emit", "fail_start",
    "feed_ws", "gate_loop", "go", "go_args", "hb_ws", "health_loop", "health_tick", "history", "hold", "home",
    "home_line_check", "index", "ingest", "keep", "kept_steps", "lease_msg", "lease_to", "live_sh", "llm_check",
    "llm_job_tick", "load_settings", "local_path", "look", "look_busy", "look_in_flight", "look_now", "look_png",
    "look_times", "looking", "looks", "looks_dir", "model_for", "models", "newest_scene", "note", "outbox",
    "own_cpu", "page_of", "pages", "persona_fields", "poses", "post", "ramp_h", "ramp_note", "refuse", "reply_wav",
    "run_drive", "run_file", "run_home", "run_home_result", "run_look", "run_timing", "runs", "save_json",
    "save_session", "scenario_for", "scenario_id", "scenario_ids", "send_all", "server_id", "session_env",
    "session_msg", "setup_cmd", "setup_msg", "sight_jpg", "start_pose_joints", "start_session", "static",
    "stations", "stop_start", "system_prompt", "tail_loop", "teardown", "tts_size", "unhold", "voice_last_words",
    "voice_parked", "watch", "word_edits", "ws",
]
ROUTES = [  # (method, path) of every route make_app registered before the split
    ("GET", "/"), ("GET", "/bench/play/{id}"), ("GET", "/bench/runs/{id}"), ("GET", "/bench/skill/{id}"),
    ("GET", "/bench/skills"), ("GET", "/bench/status"), ("GET", "/bench/tape/{id}"), ("GET", "/factory/job/{job}"),
    ("GET", "/factory/job/{job}/file/{path}"), ("GET", "/factory/job/{job}/preview/{stage}/{name}"),
    ("GET", "/factory/jobs"), ("GET", "/factory/wip"), ("GET", "/feed"), ("GET", "/hb"),
    ("GET", "/library/mesh/{item}/{path}"), ("GET", "/library/objects"), ("GET", "/library/safety"),
    ("GET", "/looks"), ("GET", "/looks/now"), ("GET", "/looks/{stamp}"), ("GET", "/looks/{stamp}/marked.png"),
    ("GET", "/nav/map"), ("GET", "/next"), ("GET", "/rally/run/{name}"), ("GET", "/rally/runs"), ("GET", "/ramp"),
    ("GET", "/replies/{name}"), ("GET", "/review/list"), ("GET", "/review/run"), ("GET", "/runs"),
    ("GET", "/runs/{dir}/{name}"), ("GET", "/runs/{name}"), ("GET", "/sight/{dir}/{name}"), ("GET", "/skillsets"),
    ("GET", "/skillsets/index"), ("GET", "/static/{name}"), ("GET", "/v3/look/{stamp}"),
    ("GET", "/v3/look/{stamp}/{what}"), ("GET", "/v3/rig"), ("GET", "/v3/stats"), ("GET", "/v3/ws"), ("GET", "/ws"),
    ("HEAD", "/"), ("HEAD", "/bench/play/{id}"), ("HEAD", "/bench/runs/{id}"), ("HEAD", "/bench/skill/{id}"),
    ("HEAD", "/bench/skills"), ("HEAD", "/bench/status"), ("HEAD", "/bench/tape/{id}"),
    ("HEAD", "/factory/job/{job}"), ("HEAD", "/factory/job/{job}/file/{path}"),
    ("HEAD", "/factory/job/{job}/preview/{stage}/{name}"), ("HEAD", "/factory/jobs"), ("HEAD", "/factory/wip"),
    ("HEAD", "/feed"), ("HEAD", "/hb"), ("HEAD", "/library/mesh/{item}/{path}"), ("HEAD", "/library/objects"),
    ("HEAD", "/library/safety"), ("HEAD", "/looks"), ("HEAD", "/looks/now"), ("HEAD", "/looks/{stamp}"),
    ("HEAD", "/looks/{stamp}/marked.png"), ("HEAD", "/nav/map"), ("HEAD", "/next"), ("HEAD", "/rally/run/{name}"),
    ("HEAD", "/rally/runs"), ("HEAD", "/ramp"), ("HEAD", "/replies/{name}"), ("HEAD", "/review/list"),
    ("HEAD", "/review/run"), ("HEAD", "/runs"), ("HEAD", "/runs/{dir}/{name}"), ("HEAD", "/runs/{name}"),
    ("HEAD", "/sight/{dir}/{name}"), ("HEAD", "/skillsets"), ("HEAD", "/skillsets/index"),
    ("HEAD", "/static/{name}"), ("HEAD", "/v3/look/{stamp}"), ("HEAD", "/v3/look/{stamp}/{what}"),
    ("HEAD", "/v3/rig"), ("HEAD", "/v3/stats"), ("HEAD", "/v3/ws"), ("HEAD", "/ws"), ("POST", "/bench/runs"),
    ("POST", "/bench/runs/{id}/stop"), ("POST", "/ramp/note"), ("POST", "/review/note"),
]
MIXINS = ("pages", "loops", "setup_cmds", "session", "homing", "views", "looks", "commands")


def test_every_old_name_is_still_importable_from_server():
    from roplay.runtime.g2.console import server

    assert [n for n in NAMES if not hasattr(server, n)] == []


def test_console_has_every_method_once():
    from roplay.runtime.g2.console.server import Console

    assert [m for m in METHODS if not hasattr(Console, m)] == []
    owners = {}
    for k in Console.__mro__[:-1]:
        for name in vars(k):
            if not name.startswith("__"):
                owners.setdefault(name, []).append(k.__name__)
    assert {n: o for n, o in owners.items() if len(o) > 1} == {}  # (a second definition would shadow by base order)
    assert sorted(n for n in owners if n not in METHODS) == []  # and the split added none


def test_the_routes_are_the_same(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console.server import make_app

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path / "gate"))
    app = make_app(str(tmp_path / "live.log"), "http://127.0.0.1:9", data=str(tmp_path))
    assert sorted({(r.method, r.resource.canonical) for r in app.router.routes()}) == sorted(ROUTES)


def test_one_object_behind_the_old_and_the_new_import_path():
    """A re-export is the same object, not a copy: SETTINGS edited through either path is one dict, one logger, one Health."""
    from roplay.runtime.g2.console import common, health, server

    for name in ("SETTINGS", "SETTING_INFO", "ID", "log", "gate_msg", "hold_path", "origin_ok", "file_tail", "helper_may_beat",
                 "scenarios", "personas"):
        assert getattr(server, name) is getattr(common, name), name
    assert server.Health is health.Health
    assert (server.HERE, server.G2, server.ROOT) == (common.HERE, common.G2, common.ROOT)
    # HERE (and so G2, ROOT, LIVE_SH, HOME_CMD, DRIVE_CMD) is still server.py's own folder: common.py must stay beside it
    assert server.HERE == os.path.dirname(os.path.abspath(server.__file__))
    assert server.STATIC == os.path.join(server.HERE, "static")


def test_static_and_its_readers_stay_in_server():
    """tests swap server.STATIC (test_console_page_served_when_built): a reader in another module would not see the swap."""
    from roplay.runtime.g2.console import server

    for f in (server.bundle_id, server.model_name, server.Console.server_id, server.Console.index, server.Console.ws,
              server.Console.static):
        assert f.__globals__ is vars(server), f.__qualname__
    import importlib

    for m in ("common", "health") + MIXINS:  # and no other split module reads it
        mod = importlib.import_module("roplay.runtime.g2.console." + m)
        assert "STATIC" not in vars(mod), m
        assert "bundle_id(" not in inspect.getsource(mod) and "model_name(" not in inspect.getsource(mod), m


def test_static_swap_reaches_every_reader(tmp_path, monkeypatch):
    from roplay.runtime.g2.console import server

    monkeypatch.delenv("ROPLAY_FAKE_BUNDLE", raising=False)
    monkeypatch.setattr(server, "STATIC", str(tmp_path))
    assert server.model_name() is None and server.bundle_id() is None
    (tmp_path / "g2_model-abc.json").write_text("{}")
    (tmp_path / "next.html").write_text('<script src="/static/next-app-1a2b.js"></script>')
    assert server.model_name() == "g2_model-abc.json" and server.bundle_id() == "next-app-1a2b.js"


# --- pieces that moved (or stayed) with no test of their own before the split: their behaviour as it was ---------------
import asyncio  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture
def con(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console.server import Console

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path / "gate"))
    return Console(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(tmp_path))


def _get(handler, path, **match):
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    try:
        return asyncio.run(handler(make_mocked_request("GET", path, match_info=match)))
    except web.HTTPNotFound:
        return 404


def test_reply_wav_serves_only_reply_files(con, tmp_path):
    from aiohttp import web

    (tmp_path / "replies").mkdir()
    (tmp_path / "replies" / "reply_20261221_101500.wav").write_bytes(b"RIFF")
    (tmp_path / "replies" / "notes.wav").write_bytes(b"RIFF")
    r = _get(con.reply_wav, "/replies/reply_20261221_101500.wav", name="reply_20261221_101500.wav")
    assert isinstance(r, web.FileResponse) and r.headers["Cache-Control"] == "no-store"
    assert _get(con.reply_wav, "/replies/notes.wav", name="notes.wav") == 404  # (there, but not a reply's name)
    assert _get(con.reply_wav, "/replies/reply_1.wav", name="reply_1.wav") == 404  # (the name fits, no file)


def test_sight_jpg_serves_only_a_sessions_frames(con, tmp_path):
    from aiohttp import web

    d = tmp_path / "sight" / "20261221_101500"
    d.mkdir(parents=True)
    (d / "00001_0.jpg").write_bytes(b"\xff\xd8")
    (d / "secret.jpg").write_bytes(b"\xff\xd8")
    r = _get(con.sight_jpg, "/sight/20261221_101500/00001_0.jpg", dir="20261221_101500", name="00001_0.jpg")
    assert isinstance(r, web.FileResponse) and r.headers["Cache-Control"] == "public, max-age=86400"
    assert _get(con.sight_jpg, "/sight/20261221_101500/secret.jpg", dir="20261221_101500", name="secret.jpg") == 404
    assert _get(con.sight_jpg, "/sight/../00001_0.jpg", dir="..", name="00001_0.jpg") == 404
    assert _get(con.sight_jpg, "/sight/20261221_101500/00002_0.jpg", dir="20261221_101500", name="00002_0.jpg") == 404


def test_static_serves_plain_names_from_the_static_folder(con, tmp_path, monkeypatch):
    from aiohttp import web
    from roplay.runtime.g2.console import server

    monkeypatch.setattr(server, "STATIC", str(tmp_path))
    (tmp_path / "three-abc.js").write_text("//")
    (tmp_path / ".hidden").write_text("x")
    r = _get(con.static, "/static/three-abc.js", name="three-abc.js")
    assert isinstance(r, web.FileResponse) and r.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    for bad in (".hidden", "gate/x", "missing.js"):
        assert _get(con.static, "/static/" + bad, name=bad) == 404


def test_drop_client_forgets_the_page_and_closes_it(con):
    closed = []

    class WS:
        async def close(self):
            closed.append(1)

    async def go():
        ws = WS()
        con.clients.add(ws)
        box = con.outbox(ws)
        con.drop_client(ws, "test: far behind")
        assert ws not in con.clients and ws not in con.outboxes and box.dropped
        await asyncio.gather(*list(con.tasks))
        assert closed == [1] and not con.tasks
        con.drop_client(object(), "test: a page never added, with no close()")  # nothing to forget: no error

    asyncio.run(go())


def test_llm_check_says_why_or_none(con, monkeypatch):
    monkeypatch.setattr(con.health, "look", lambda url: {"ok": True})
    assert con.llm_check("http://x:1") is None
    monkeypatch.setattr(con.health, "look", lambda url: {"ok": False, "err": "URLError"})
    assert con.llm_check("http://x:1") == "http://x:1 not answering (URLError)"


def test_system_prompt_is_the_jobs_prompt_the_personas_and_the_spoken_style(con):
    from roplay.scenario import load_job
    from roplay.voice.loop import SPOKEN_STYLE

    p = con.personas[0]["id"]
    s = con.system_prompt(p, "fast_food")
    assert s.endswith(SPOKEN_STYLE) and load_job("fast_food").system_prompt.strip()[:60] in s
    assert con.system_prompt(p, "no_such_scenario") == s  # (an unknown scenario: fast_food's)
    assert con.system_prompt("no_such_persona", "fast_food").endswith(SPOKEN_STYLE)


def test_health_reads_the_voice_loops_arguments_and_pids(monkeypatch):
    from roplay.runtime.g2.console.server import Health

    assert Health._alive(str(os.getpid())) and not Health._alive("not a pid") and not Health._alive("99999999")
    assert Health._cmdline("no_such_pid") is None
    h = Health("http://127.0.0.1:9")
    cmds = [("7", b"python -m something.else --persona nope"),
            ("8", b"python -m roplay.runtime.g2.voice.run loop --persona sam --scenario cleanup --role")]
    monkeypatch.setattr(Health, "_cmdlines", staticmethod(lambda: iter(cmds)))
    assert h.voice_args() == {"persona": "sam", "scenario": "cleanup", "role": None}  # (--role with no value: not read)
    monkeypatch.setattr(Health, "_cmdlines", staticmethod(lambda: iter(cmds[:1])))
    assert h.voice_args() == {"persona": "default", "scenario": None, "role": None}


def test_feed_socket_refuses_other_origins_and_forgets_a_closed_page(con):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

    r = asyncio.run(con.feed_ws(make_mocked_request("GET", "/feed", headers={"Origin": "http://evil.example", "Host": "127.0.0.1:8790"})))
    assert r.status == 403

    async def go():
        app = web.Application()
        app.router.add_get("/feed", con.feed_ws)
        async with TestClient(TestServer(app)) as cl:
            ws = await cl.ws_connect("/feed")
            await ws.send_str("not json")
            await ws.send_str("[1, 2]")
            for _ in range(100):
                if con.feed.clients:
                    break
                await asyncio.sleep(0.01)
            assert len(con.feed.clients) == 1
            await ws.close()
            for _ in range(100):
                if not con.feed.clients:
                    break
                await asyncio.sleep(0.01)
            assert not con.feed.clients
        assert con.feed.proc is None  # (no page asked for anything: the feed process never started)

    asyncio.run(go())
