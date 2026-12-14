"""Console v2 M9 (plan console_redesign_1213 f5 Runs; user Q30-33: every kind grouped by day, minimal, our own replay,
notes): console/runsdesk.py on the real formats -- the pick and its trajectory as a live session writes them
(fake_live.write_session), a rally stage's summary from the stage script's own `report`, the event spine's day file
from the spine itself, a session log as save_session writes it. Read only; no robot, no twin."""

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from aiohttp import web  # noqa: E402

from roplay.runtime.g2.console import events as E  # noqa: E402
from roplay.runtime.g2.console import fake_live, runsdesk as R  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
DAY = "20261208"
T_SESSION = time.mktime(time.strptime("20261208101500", "%Y%m%d%H%M%S"))


def seed(data: Path, monkeypatch) -> dict:
    out = fake_live.write_session(data)  # a4/picks/<stamp>_can_0.json + .traj.json, the a4 session record
    sd = data / "sessions"
    sd.mkdir()
    log = sd / "20261208_101500_mateo.log"
    log.write_text("10:15:01.250 INFO  voice   heard: grab me the red can\n"
                   "10:15:02.000 WARN  console FETCH refused: system PAUSE (console)\n"
                   "Traceback (most recent call last):\n"
                   "10:16:30.5 INFO  voice   said: done\n")
    end = T_SESSION + 120
    import os
    os.utime(log, (end, end))
    (data / "bench").mkdir(exist_ok=True)
    (data / "bench" / "plays.jsonl").write_text(json.dumps({"at": T_SESSION + 300, "skill": "wave", "ok": False,
                                                            "why": "robot moved: rehearse again", "run": "r1",
                                                            "times": {"played_s": 4.0}}) + "\nnot json\n")
    clock = [T_SESSION + 2.0]
    sp = E.Spine(str(data), clock=lambda: clock[0])
    sp.make("refusal", cmd="fetch", why="system PAUSE", fix={"label": "Resume"}, source="tool", by_page=None)
    clock[0] = T_SESSION + 400.0
    sp.make("fault", what="raised", id="arm_l_estop", text="left arm e-stop pressed", code=None, state="new", by_page=None)
    clock[0] = T_SESSION + 430.0
    sp.make("fault", what="cleared", id="arm_l_estop", text="left arm e-stop pressed", code=None, state="gone", by_page=None)
    clock[0] = T_SESSION + 9000.0
    sp.make("state", what="gate", was="start", now="open", why="GO")
    sp.flush()
    sp.close()
    monkeypatch.setenv("ROPLAY_DATA", str(data))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("play_rally_robot", None)
    import play_rally_robot as stage
    d = stage.out_dir("glide")
    stage.report(d, {"stop: person": stage.line(1, "0", False), "watch_ready": stage.line(1, "1", True)}, {"note": "t"})
    out["rally"] = d.name
    return out


def test_every_kind_is_listed_by_day_without_opening_a_run(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    v = R.list_runs(str(tmp_path), 30, R.DayFiles(), now=T_SESSION + 86400 * 6)
    kinds = {r["kind"] for r in v["runs"]}
    assert {"session", "pick", "play", "fault"} <= kinds
    by = {r["id"]: r for r in v["runs"]}
    s = by["session:20261208_101500_mateo.log"]
    assert s["day"] == DAY and s["at"] == T_SESSION and s["end"] == T_SESSION + 120 and s["label"] == "mateo"
    p = by["pick:a4/picks/20261208_101540_can_0.json"]
    assert p["label"] == "can_0" and p["has3d"] and p["day"] == DAY
    assert by["session:a4/20261208_101500_live_real.json"]["label"].startswith("a4:")
    pl = [r for r in v["runs"] if r["kind"] == "play"][0]
    assert pl["label"] == "wave" and pl["ok"] is False and "rehearse" in pl["why"]
    f = [r for r in v["runs"] if r["kind"] == "fault"]
    assert len(f) == 1 and f[0]["label"] == "left arm e-stop pressed"  # (raised only: the clear is the same fault)
    assert [r["at"] for r in v["runs"]] == sorted((r["at"] for r in v["runs"]), reverse=True)
    # the rally's run is today's (its folder is named by the clock): listed with a window that reaches it
    v = R.list_runs(str(tmp_path), 30, R.DayFiles())
    assert any(r["kind"] == "rally" and r["label"] == "glide" and r["ok"] is False for r in v["runs"])
    # older than the window (by their last write): not listed
    assert not R.list_runs(str(tmp_path), 1, R.DayFiles(), now=time.time() + 86400 * 3)["runs"]


def test_a_session_has_its_lines_and_the_events_in_its_window(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    v = R.run_view(str(tmp_path), "session:20261208_101500_mateo.log", R.DayFiles())
    assert v["t0"] == T_SESSION and v["t1"] == T_SESSION + 120
    assert [ln["at"] - T_SESSION for ln in v["lines"]] == [pytest.approx(1.25), pytest.approx(2.0), pytest.approx(90.5)]
    assert v["lines"][1]["lvl"] == "WARN" and "Traceback" in v["lines"][1]["msg"]  # a continuation joins its line
    assert [e["kind"] for e in v["events"]] == ["refusal"]  # the fault (400 s in) is outside the window
    assert v["ok"] is None and v["notes"] == []


def test_a_pick_has_its_verdict_scene_and_trajectory(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    v = R.run_view(str(tmp_path), "pick:a4/picks/20261208_101540_can_0.json", R.DayFiles())
    assert v["traj"] == "a4/picks/20261208_101540_can_0.traj.json"
    assert v["t0"] == T_SESSION + 40 and v["t1"] == pytest.approx(T_SESSION + 40 + 16.0) and v["ok"] is True and v["why"] == "done"
    assert v["detail"]["item"] == "can_0" and v["detail"]["rehearsal"]["ok"] and v["scene"]["items"]


def test_a_fault_play_and_rally_have_their_windows(tmp_path, monkeypatch):
    out = seed(tmp_path, monkeypatch)
    files = R.DayFiles()
    fid = [r for r in R.list_runs(str(tmp_path), 30, files, now=T_SESSION + 86400)["runs"] if r["kind"] == "fault"][0]["id"]
    v = R.run_view(str(tmp_path), fid, files)
    assert v["t0"] == T_SESSION + 400 - R.FAULT_PAD_S and v["t1"] == T_SESSION + 430 + R.FAULT_PAD_S
    assert v["detail"]["cleared_at"] == T_SESSION + 430 and v["ok"] is False
    assert [e.get("what") for e in v["events"]] == ["raised", "cleared"]
    v = R.run_view(str(tmp_path), f"play:{T_SESSION + 300:.3f}", files)
    assert v["t1"] - v["t0"] == 4.0 and v["ok"] is False and "rehearse" in v["why"]
    v = R.run_view(str(tmp_path), "rally:" + out["rally"], files)
    assert v["ok"] is False and v["why"] == "failed: stop: person" and v["t1"] - v["t0"] == R.RALLY_WINDOW_S


@pytest.mark.parametrize("rid", ["nope:x", "session:../../etc/passwd", "pick:a4/../../x.json", "session:", "fault:abc",
                                 "play:1.0", "rally:../x", "pick:ping_pong/x/summary.json"])
def test_a_bad_or_missing_id_is_not_found(tmp_path, monkeypatch, rid):
    seed(tmp_path, monkeypatch)
    assert R.run_view(str(tmp_path), rid, R.DayFiles()) is None


def test_the_day_files_are_parsed_once_per_change(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    files, calls = R.DayFiles(), []
    real = R._jsonl
    monkeypatch.setattr(R, "_jsonl", lambda p, keep=None: calls.append(p) or real(p, keep))
    files.events(str(tmp_path), DAY)
    files.events(str(tmp_path), DAY)
    assert len(calls) == 1
    with open(E.day_file(str(tmp_path), T_SESSION), "a") as f:
        f.write(json.dumps({"kind": "state", "at": T_SESSION + 1}) + "\n")
    assert len(files.events(str(tmp_path), DAY)) == 5 and len(calls) == 2


def test_notes_are_kept_and_shown_on_their_run(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    rid = "session:20261208_101500_mateo.log"
    n = R.add_note(str(tmp_path), {"run": rid, "t": 2.0, "text": "  the refusal came before the brain asked  "}, "p1")
    assert n["text"] == "the refusal came before the brain asked" and n["t"] == 2.0 and n["by_page"] == "p1"
    for bad in ({"run": rid, "t": 1, "text": " "}, {"run": "x:y", "t": 1, "text": "a"}, {"run": rid, "t": -1, "text": "a"},
                {"run": rid, "t": "1", "text": "a"}):
        with pytest.raises(ValueError):
            R.add_note(str(tmp_path), bad)
    assert len(R.add_note(str(tmp_path), {"run": rid, "t": 0, "text": "x" * 900})["text"]) == R.NOTE_MAX
    assert [x["t"] for x in R.run_view(str(tmp_path), rid, R.DayFiles())["notes"]] == [2.0, 0.0]
    row = [r for r in R.list_runs(str(tmp_path), 30, R.DayFiles(), now=T_SESSION + 86400)["runs"] if r["id"] == rid][0]
    assert row["notes"] == 2


def test_the_routes_read_and_the_note_needs_the_consoles_origin(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    from roplay.runtime.g2.console.server import origin_ok

    class C:
        data = str(tmp_path)

    async def go():
        app = web.Application()
        R.install(app, C(), origin_ok)
        async with TestClient(TestServer(app)) as cl:
            r = await cl.get("/review/list?days=90")
            assert r.status == 200 and (await r.json())["runs"]
            assert (await cl.get("/review/list?days=x")).status == 400
            r = await cl.get("/review/run", params={"id": "session:20261208_101500_mateo.log"})
            assert r.status == 200 and (await r.json())["lines"]
            assert (await cl.get("/review/run", params={"id": "session:nope.log"})).status == 404
            body = {"run": "session:20261208_101500_mateo.log", "t": 1.5, "text": "hi"}
            assert (await cl.post("/review/note", json=body, headers={"Origin": "http://evil.example"})).status == 403
            host = f"{cl.host}:{cl.port}"
            r = await cl.post("/review/note", json=body, headers={"Origin": f"http://{host}"})
            assert r.status == 200 and (await r.json())["text"] == "hi"
            assert (await cl.post("/review/note", json={**body, "text": ""}, headers={"Origin": f"http://{host}"})).status == 400
    asyncio.run(go())


def test_the_desk_is_installed_on_the_console(tmp_path):
    from roplay.runtime.g2.console import server

    src = Path(server.__file__).read_text()
    assert "runsdesk.install(app, c, origin_ok)" in src
