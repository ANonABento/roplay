"""Console v2 M6 (plan console_redesign_1213, user Q25): rehearsals persist on disk -- a finished twin run survives a
console restart (the page's cache, Play's `rehearsed` check, the status matrix) -- and robot plays are kept."""

import asyncio
import json
import os
import time

import pytest

pytest.importorskip("aiohttp")
from test_console_server import console  # noqa: E402,F401  (the console fixture)
from test_console_bench import _passed_run  # noqa: E402

from roplay.runtime.g2.console import bench as B  # noqa: E402


def _finished(b, tmp_path):
    r = _passed_run(b, tmp_path)
    r.scene, r.frames = {"names": ["j"]}, {"time": [0.0, 0.1], "q": [[0.0], [0.1]], "base": [], "b": []}
    b.save_run(r)
    return r


def test_a_finished_rehearsal_survives_a_console_restart(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    r = _finished(b, tmp_path)
    d = b.store()
    assert os.path.exists(os.path.join(d, f"{r.id}.json")) and os.path.exists(os.path.join(d, f"{r.id}.frames.json"))
    assert "frames" not in json.load(open(os.path.join(d, f"{r.id}.json")))  # the meta file stays small
    again = B.Bench(c)  # the console restarted: a new bench reads the disk
    got = again.runs[r.id]
    assert got.frames_file and got.frames["time"] == []  # the frames wait on disk until viewed
    assert again.cached("run", r.spec) is got  # the page's cache: no new twin run for the same settings
    by = {x["name"]: x for x in again.checks(got, r.spec)}
    assert by["rehearsed"]["ok"] and by["passed"]["ok"]  # Play's own checks read it as rehearsed (same bytes, fresh)
    got.load_frames()
    assert got.frames["time"] == [0.0, 0.1] and got.scene == {"names": ["j"]} and got.frames_file is None
    st = again.status()
    row = st["skills"]["test/s"]["rehearsal"]
    assert row["id"] == r.id and row["verdict"] == "pass" and row["from_here"] and row["manifest_same"]
    assert st["max_age_s"] == B.REHEARSAL_MAX_AGE_S


def test_a_persisted_rehearsal_still_goes_stale_and_follows_its_manifest(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    r = _finished(b, tmp_path)
    r.ended = time.time() - B.REHEARSAL_MAX_AGE_S - 1
    b.save_run(r, frames=False)
    again = B.Bench(c)
    by = {x["name"]: x for x in again.checks(again.runs[r.id], r.spec)}
    assert not by["rehearsed"]["ok"] and "min old" in by["rehearsed"]["why"]
    (tmp_path / "skill.yaml").write_text("name: s2\n")  # the manifest changed: not the same skill any more
    assert again.cached("run", r.spec) is None and not again.status()["skills"]["test/s"]["rehearsal"]["manifest_same"]


def test_disk_keeps_the_newest_runs_only(console, tmp_path, monkeypatch):
    c, ws, gate, cmd = console
    b = B.of(c)
    ids = []
    for i in range(5):
        r = _finished(b, tmp_path)
        os.utime(os.path.join(b.store(), f"{r.id}.json"), (time.time() - 10 + i, time.time() - 10 + i))
        ids.append(r.id)
    monkeypatch.setattr(B, "KEEP_DISK", 3)
    r = _finished(b, tmp_path)  # a save prunes the oldest; the run it saves always stays (even with the same mtime)
    ids.append(r.id)
    left = {n[:-5] for n in os.listdir(b.store()) if n.endswith(".json") and not n.endswith(".frames.json")}
    assert left == set(ids[-3:]) and not os.path.exists(os.path.join(b.store(), f"{ids[0]}.frames.json"))


def test_a_robot_play_is_kept_for_the_matrix(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    b.save_play({"ok": True, "why": "played", "skill": "wave", "at": 5.0, "speed_mode": "operator"})
    b.save_play({"ok": False, "why": "the robot moved", "skill": "wave", "at": 6.0, "speed_mode": "operator"})
    again = B.Bench(c)
    assert again.status()["plays"]["wave"]["why"] == "the robot moved" and again.last_play["at"] == 6.0


def test_the_run_route_reads_a_disk_run_off_the_loop(console, tmp_path):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    c, ws, gate, cmd = console
    r = _finished(B.of(c), tmp_path)
    c.bench = None
    app = web.Application()
    b = B.install(app, c)
    assert b.runs[r.id].frames_file

    async def go():
        async with TestClient(TestServer(app)) as cl:
            v = await (await cl.get(f"/bench/runs/{r.id}")).json()
            assert v["state"] == "done" and v["frames"]["n"] == 2 and v["scene"] == {"names": ["j"]}
            st = await (await cl.get("/bench/status")).json()
            assert st["skills"]["test/s"]["rehearsal"]["id"] == r.id

    asyncio.run(go())
