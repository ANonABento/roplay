"""The console's skill bench (roplay/runtime/g2/console/bench.py): its routes on the live app (a twin run as a
subprocess, frames as they come, one run at a time, the origin check) and Play on robot against a stub player:
nothing reaches a robot; the stub stands where the robot's skill player would."""

import asyncio
import json
import time

import pytest

aiohttp = pytest.importorskip("aiohttp")
from test_console_server import console, refused  # noqa: E402,F401  (the console fixture: a Console and its gate)
from test_console_v3 import app, run  # noqa: E402,F401  (the live app fixture)
from test_factory_bench import registry  # noqa: E402,F401  (a registry folder with a hand-made nod)

from roplay.runtime.g2.console import bench as B  # noqa: E402

POLL_S = 0.2
WAIT_S = 180.0


async def _wait(cl, rid):
    t0 = time.monotonic()
    got = {"n": 0}
    while time.monotonic() - t0 < WAIT_S:
        v = await (await cl.get(f"/bench/runs/{rid}?from={got['n']}")).json()
        got["n"] += len(v["frames"]["time"])
        if v["scene"] is not None:
            got["scene"] = v["scene"]
        if v["state"] != "running":
            return v, got
        await asyncio.sleep(POLL_S)
    raise AssertionError("the bench run did not end")


def test_bench_routes_run_one_twin_run_at_a_time(app, registry):
    from aiohttp.test_utils import TestClient, TestServer

    from roplay.runtime.g2 import motion_gate

    a, _ = app
    spec = {"skill": "test/bench_nod", "scene": "table"}

    async def go():
        async with TestClient(TestServer(a)) as cl:
            before = motion_gate.state()
            sk = await (await cl.get("/bench/skills")).json()
            assert "test/bench_nod" in [s["id"] for s in sk["skills"]] and sk["player"] is False
            d = await (await cl.get("/bench/skill/test/bench_nod")).json()
            assert d["speed_info"]["robot_class"] == "near"
            assert (await cl.get("/bench/skill/test/nope")).status == 404
            assert (await cl.post("/bench/runs", json={"spec": {"skill": "x"}})).status == 422
            assert (await cl.post("/bench/runs", json={"spec": spec},
                                  headers={"Origin": "http://evil.example"})).status == 403
            r = await cl.post("/bench/runs", json={"spec": spec})
            rid = (await r.json())["id"]
            busy = await cl.post("/bench/runs", json={"spec": spec})
            assert busy.status == 409  # one at a time
            v, got = await _wait(cl, rid)
            assert v["state"] == "done", v["error"]
            assert v["result"]["verdict"] == "pass" and got["n"] == v["frames"]["n"] == v["result"]["frames"]
            assert got["scene"]["names"] and v["key"]
            play = await (await cl.get(f"/bench/play/{rid}")).json()
            checks = {c["name"]: c for c in play["checks"]}
            assert not play["ok"] and checks["rehearsed"]["ok"] and checks["passed"]["ok"] and checks["robot caps"]["ok"]
            assert not checks["player"]["ok"] and not checks["cleared"]["ok"]  # no player in the repo; real_ok false
            assert motion_gate.state() == before  # a twin run never touches the gate
    run(go())


def _passed_run(bench, tmp_path, cls="near", verdict="pass", real_ok=True):
    """A finished rehearsal, as a bench run leaves it, of a manifest file on disk."""
    f = tmp_path / "skill.yaml"
    f.write_text("name: s\n")
    r = B.Run("run", B.normal_spec({"skill": "test/s", "scene": "table", "speed_class": cls}))
    r.state, r.ended, r.key, r.file, r.digest = "done", time.time(), "k1", str(f), B.file_digest(str(f))
    r.result = {"verdict": verdict, "ran": verdict == "pass", "real_ok": real_ok, "name": "s",
                "timing": {"class": cls, "robot_caps": cls == "near", "over": []}, "times": {"played_s": 1.0}}
    bench.runs[r.id] = r
    return r


def test_play_on_robot_needs_every_check_and_runs_like_drive(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    args = tmp_path / "args"
    b.skill_cmd = f"echo \"$@\" > {args}; echo RESULT '{{\"ok\": true, \"why\": \"played\"}}'; echo"
    good = _passed_run(b, tmp_path)
    c.boot_gate()
    gate.heartbeat()

    def play(r, spec=None):
        ws.sent.clear()
        cmd({"cmd": "skill_play", "run": r.id, "spec": spec if spec is not None else r.spec})

    play(good, {**good.spec, "scene": "tight"})  # not the run that was rehearsed
    assert refused(ws, "skill_play") and not args.exists()
    for bad in (_passed_run(b, tmp_path, cls="transit"), _passed_run(b, tmp_path, verdict="refused"),
                _passed_run(b, tmp_path, real_ok=False)):
        play(bad)
        assert refused(ws, "skill_play") and not args.exists(), bad.result
    b.skill_cmd = ""
    play(good)
    assert refused(ws, "skill_play") and not args.exists()  # no player configured
    b.skill_cmd = f"echo \"$@\" > {args}; echo RESULT '{{\"ok\": true, \"why\": \"played\"}}'; echo"
    gate.stop("test")
    gate.heartbeat()
    play(good)
    assert refused(ws, "skill_play") and not args.exists()  # STOPPED: RESET first
    gate.start("test")
    gate.end_heartbeat()
    play(good)
    assert refused(ws, "skill_play") and not args.exists()  # no dead-man
    gate.heartbeat()
    play(good, {"skill": "test/s", "speed_class": "near", "scene": "table"})  # the page's own spelling of the same run
    assert not refused(ws, "skill_play") and args.read_text().split()[1:] == ["s", str(tmp_path / "bench" / "k1.json")]
    assert gate.state()[0] == "start"  # closed again after the move
    assert any(m.get("t") == "skill_play" and m["ok"] for m in ws.sent)
    rec = json.loads((tmp_path / "bench" / "k1.json").read_text())
    assert rec["spec"] == good.spec and rec["key"] == "k1"
    # a player that fails in a way we do not understand leaves the gate STOPPED
    b.skill_cmd = "echo boom; exit 3; echo"
    gate.heartbeat()
    play(good)
    assert gate.state()[0] == "stop"
    # the manifest changed since the rehearsal: rehearse again
    gate.start("test")
    gate.heartbeat()
    (tmp_path / "skill.yaml").write_text("name: s\nchanged: 1\n")
    b.skill_cmd = f"echo \"$@\" > {args}; echo RESULT '{{\"ok\": true}}'; echo"
    args.unlink()
    play(good)
    assert refused(ws, "skill_play") and not args.exists()
