"""The console's skill bench (roplay/runtime/g2/console/bench.py): its routes on the live app (a twin run as a
subprocess, frames as they come, one run at a time, the origin check) and Play on robot against a stub player:
nothing reaches a robot; the stub stands where the robot's skill player would."""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

aiohttp = pytest.importorskip("aiohttp")
from test_console_server import console, refused  # noqa: E402,F401  (the console fixture: a Console and its gate)
from test_console_v3 import app, run  # noqa: E402,F401  (the live app fixture)
from test_factory_bench import registry  # noqa: E402,F401  (a registry folder with a hand-made nod)

from roplay.runtime.g2.console import bench as B  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_step_on(monkeypatch):
    """These tests pin the clear step (robot_play.yaml require_clearance, off on the robot since 12-12)."""
    monkeypatch.setattr(B, "clearance_required", lambda: True)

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


def test_failed_bench_spawn_releases_its_reservation(app, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    a, _ = app
    bench = B.of(a["console"])
    spec = {"skill": "test/bench_nod", "scene": "table"}
    monkeypatch.setattr(B, "RUNNER", ("-c", "import sys; sys.stdin.read(); print('{\"t\":\"result\"}')"))
    spawn = bench._spawn

    async def go():
        spawning = asyncio.Event()
        fail = asyncio.Event()

        async def failed_spawn():
            spawning.set()
            await fail.wait()
            raise OSError("runner unavailable")

        async with TestClient(TestServer(a)) as cl:
            monkeypatch.setattr(bench, "_spawn", failed_spawn)
            first = asyncio.create_task(cl.post("/bench/runs", json={"spec": spec}))
            await asyncio.wait_for(spawning.wait(), 2)
            try:
                busy = await cl.post("/bench/runs", json={"spec": spec})
                assert busy.status == 409
            finally:
                fail.set()
            failed = await first
            assert failed.status == 500
            assert await failed.json() == {"error": "the bench runner could not start: runner unavailable"}
            assert not bench.runs

            monkeypatch.setattr(bench, "_spawn", spawn)
            retry = await cl.post("/bench/runs", json={"spec": spec})
            assert retry.status == 200
            view, _ = await _wait(cl, (await retry.json())["id"])
            assert view["state"] == "done", view["error"]

    run(go())


def test_cancelled_bench_spawn_releases_its_reservation(app, monkeypatch):
    a, _ = app
    bench = B.of(a["console"])

    async def go():
        spawning = asyncio.Event()

        async def wait_to_spawn():
            spawning.set()
            await asyncio.Future()

        monkeypatch.setattr(bench, "_spawn", wait_to_spawn)
        starting = asyncio.create_task(bench.start("run", B.normal_spec({"skill": "test/bench_nod"})))
        await asyncio.wait_for(spawning.wait(), 2)
        reserved = bench.running()
        assert reserved is not None
        stopping = asyncio.create_task(bench.end(reserved, "replaced"))
        await asyncio.sleep(0)
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starting
        await asyncio.wait_for(stopping, 2)
        assert not bench.runs

    run(go())


@asynccontextmanager
async def _bench_child(source, *, limit=1 << 16):
    import sys

    proc = await asyncio.create_subprocess_exec(sys.executable, "-c", source, limit=limit,
                                                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        yield proc
    finally:
        proc.stdin.close()
        if proc.returncode is None:
            proc.kill()
        await proc.communicate()


def test_bench_worker_timeout_includes_input_drain():
    async def go():
        messages = []
        async with _bench_child("import time; time.sleep(20)") as proc:
            req = {"large_request": "x" * (2 << 20)}
            await asyncio.wait_for(B.Bench(None)._lines(proc, req, messages.append, 0.1), 2)
            assert [msg["t"] for msg in messages] == ["error"]
            assert "took over" in messages[0]["why"]
            assert proc.returncode is not None and proc.stdout.at_eof()

    run(go())


def test_cancelling_a_bench_worker_reaps_the_child():
    async def go():
        ready = asyncio.Event()
        source = 'import sys, time; sys.stdin.read(); print(\'{"t":"ready"}\', flush=True); time.sleep(20)'
        async with _bench_child(source) as proc:
            task = asyncio.create_task(B.Bench(None)._lines(proc, {}, lambda _: ready.set(), 20))
            await asyncio.wait_for(ready.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert proc.returncode is not None and proc.stdout.at_eof()

    run(go())


def test_bench_worker_io_error_reaps_the_child():
    async def go():
        messages = []
        source = "import os, time; os.close(0); print('ready', flush=True); time.sleep(20)"
        async with _bench_child(source) as proc:
            assert await asyncio.wait_for(proc.stdout.readline(), 2) == b"ready\n"
            await asyncio.wait_for(B.Bench(None)._lines(proc, {}, messages.append, 20), 2)
            assert [msg["t"] for msg in messages] == ["error"]
            assert "I/O failed" in messages[0]["why"]
            assert proc.returncode is not None and proc.stdout.at_eof()

    run(go())


def test_bench_worker_reaps_child_when_stdout_is_paused():
    async def go():
        source = "import sys, time; sys.stdin.read(); sys.stdout.write('x' * (1 << 20)); sys.stdout.flush(); time.sleep(20)"
        async with _bench_child(source, limit=64) as proc:
            with pytest.raises(ValueError):
                await asyncio.wait_for(B.Bench(None)._lines(proc, {}, lambda _: None, 20), 2)
            assert proc.returncode is not None and proc.stdout.at_eof()

    run(go())


def test_timed_out_bench_worker_does_not_finish_as_success(monkeypatch):
    bench = B.Bench(SimpleNamespace(data="", tasks=set()))
    source = 'import sys, time; sys.stdin.read(); print(\'{"t":"result"}\', flush=True)'
    monkeypatch.setattr(B, "RUNNER", ("-c", f"{source}; time.sleep(20)"))
    monkeypatch.setattr(B, "RUN_TIMEOUT_S", 1)

    async def go():
        worker = await bench.start("run", {})
        task, = bench.c.tasks
        await asyncio.wait_for(task, 3)
        assert worker.state == "error" and "took over" in worker.error
        assert worker.result is not None and worker.proc.returncode is not None
        assert bench.running() is None

        monkeypatch.setattr(B, "RUNNER", ("-c", source))
        retry = await bench.start("run", {})
        task, = bench.c.tasks
        await asyncio.wait_for(task, 3)
        assert retry.state == "done" and bench.running() is None

    run(go())


def test_the_page_cache_a_replaced_run_and_the_saved_tape(app, registry):
    """A finished run of the same settings comes back from memory; a run still going is ended when the page's
    settings move on (replace); a gesture's saved tape is served without a twin."""
    from aiohttp.test_utils import TestClient, TestServer

    a, _ = app
    c = a["console"]
    robot = B.robot_cap()
    spec = {"skill": "test/bench_nod", "scene": "open", "speed_rad_s": robot}

    async def go():
        async with TestClient(TestServer(a)) as cl:
            sk = await (await cl.get("/bench/skills")).json()
            # the slider's robot mark: the speed the robot runs at in the console's speed setting (near or operator)
            use = B.speed_now(B.of(c).mode())
            assert sk["speed"]["robot"] == use["cap_rad_s"] and sk["speed"]["mode"] == use["mode"]
            assert sk["speed"]["near"] == robot and any(e["name"] == "bench_nod" and e["twin"] == "tape" for e in sk["entries"])
            tape = await (await cl.get("/bench/tape/test/bench_nod")).json()
            assert tape["frames"]["q"] and tape["saved_speed_rad_s"] == robot
            assert (await cl.get("/bench/tape/repo/planner_pick")).status == 404
            first = await (await cl.post("/bench/runs", json={"spec": {**spec, "speed_rad_s": robot / 2}})).json()
            second = await cl.post("/bench/runs", json={"spec": spec, "replace": True})  # the settings moved on
            assert second.status == 200
            sid = (await second.json())["id"]
            old = await (await cl.get(f"/bench/runs/{first['id']}")).json()
            assert old["state"] == "error" and "replaced" in old["error"]
            v, _ = await _wait(cl, sid)
            assert v["state"] == "done" and v["result"]["verdict"] == "pass" and v["result"]["timing"]["robot_caps"]
            again = await (await cl.post("/bench/runs", json={"spec": spec})).json()
            assert again == {"id": sid, "cached": True}
            checks = {c["name"]: c for c in (await (await cl.get(f"/bench/play/{sid}")).json())["checks"]}
            assert checks["rehearsed"]["ok"] and checks["robot caps"]["ok"]
    run(go())


def test_robot_caps_need_a_speed_at_most_the_speed_in_use(console, tmp_path):
    """The speed the robot runs at in the console's setting (12-10 D1: operator by default; near the other choice):
    a rehearsal at or under it passes, faster is refused; every number from the profile."""
    c, ws, gate, cmd = console
    b = B.of(c)
    near, op = B.speed_now("near"), B.speed_now("operator")
    over = _passed_run(b, tmp_path, speed=B.robot_cap() * 2)
    under = _passed_run(b, tmp_path, speed=B.robot_cap())
    transit = _passed_run(b, tmp_path, cls="transit")
    too_fast = _passed_run(b, tmp_path, speed=op["cap_rad_s"] + 0.1)
    by = lambda r: {x["name"]: x for x in b.checks(r, r.spec)}  # noqa: E731
    c.settings["speed"] = "near"
    assert not by(over)["robot caps"]["ok"] and "rad/s" in by(over)["robot caps"]["why"]
    assert not by(transit)["robot caps"]["ok"] and by(under)["robot caps"]["ok"]
    c.settings["speed"] = "operator"
    assert op["cap_rad_s"] > near["cap_rad_s"] and op["link_m_s"] > near["link_m_s"]
    assert by(over)["robot caps"]["ok"] and by(transit)["robot caps"]["ok"] and by(under)["robot caps"]["ok"]
    assert not by(too_fast)["robot caps"]["ok"]


def _passed_run(bench, tmp_path, cls="near", verdict="pass", real_ok=True, speed=None, start="robot"):
    """A finished rehearsal, as a bench run leaves it, of a manifest file on disk, from the robot's own joints."""
    f = tmp_path / "skill.yaml"
    if not f.exists():
        f.write_text("name: s\n")
    joints = {"idx11_head_joint1": 0.0} if start == "robot" else None
    r = B.Run("run", B.normal_spec({"skill": "test/s", "scene": "table", "speed_class": cls, "speed_rad_s": speed,
                                    "start": start, "joints": joints}))
    r.state, r.ended, r.key, r.file, r.digest = "done", time.time(), "k1", str(f), B.file_digest(str(f))
    r.result = {"verdict": verdict, "ran": verdict == "pass", "real_ok": real_ok, "name": "s", "kind": "gesture",
                "timing": {"class": cls, "robot_caps": cls == "near", "over": []}, "times": {"played_s": 1.0}}
    r.plan = {"names": ["idx11_head_joint1"], "dt": 0.01, "q": [[0.0], [0.001]], "stages": [], "start": joints or {}}
    bench.runs[r.id] = r
    return r


def test_play_on_robot_needs_every_check_and_runs_like_drive(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    args = tmp_path / "args"
    b.skill_cmd = f"echo \"$@\" > {args}; echo RESULT '{{\"ok\": true, \"why\": \"played\"}}'; echo"
    good = _passed_run(b, tmp_path)
    c.settings["speed"] = "near"  # (the operator speed has its own test)
    c.boot_gate()
    gate.heartbeat()

    def play(r, spec=None):
        ws.sent.clear()
        cmd({"cmd": "skill_play", "run": r.id, "spec": spec if spec is not None else r.spec})

    play(good, {**good.spec, "scene": "tight"})  # not the run that was rehearsed
    assert refused(ws, "skill_play") and not args.exists()
    no_plan = _passed_run(b, tmp_path)
    no_plan.plan = None
    for bad in (_passed_run(b, tmp_path, cls="transit"), _passed_run(b, tmp_path, verdict="refused"),
                _passed_run(b, tmp_path, real_ok=False), _passed_run(b, tmp_path, start="reference"), no_plan):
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
    play(good, {"skill": "test/s", "speed_class": "near", "scene": "table", "start": "robot",  # the page's own spelling
                "joints": {"idx11_head_joint1": 0.0}})
    assert not refused(ws, "skill_play") and args.read_text().split()[1:] == ["s", str(tmp_path / "bench" / "k1.json")]
    assert gate.state()[0] == "start"  # closed again after the move
    assert any(m.get("t") == "skill_play" and m["ok"] and m["speed_mode"] == "near" for m in ws.sent)
    rec = json.loads((tmp_path / "bench" / "k1.json").read_text())
    assert rec["spec"] == good.spec and rec["key"] == "k1" and rec["plan"]["q"] == good.plan["q"]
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


def test_robot_cap_reads_the_profile_once_until_it_changes(monkeypatch):
    """12-11: every bench check / play loaded the whole profile (8 ms warm, 94 ms cold on the Mac) on the loop."""
    import roplay.embodiment.profile as prof

    real, n = prof.load_profile, []
    monkeypatch.setattr(prof, "load_profile", lambda name: n.append(name) or real(name))
    B._CAP.clear()
    a = B.robot_cap()
    assert B.robot_cap() == a and len(n) == 1
    B._CAP["key"] = ("changed",)  # the file changed (another mtime / size): read again
    assert B.robot_cap() == a and len(n) == 2


def test_play_at_the_operator_speed_says_so_and_runs_the_player_at_it_and_forwards_its_progress(console, tmp_path):
    c, ws, gate, cmd = console
    b = B.of(c)
    c.settings["speed"] = "operator"
    good = _passed_run(b, tmp_path, cls="transit")
    out = tmp_path / "env"
    prog = os.path.join(gate.DIR, "roplay_gesture_play.json")
    b.skill_cmd = (f"echo $ROPLAY_OPERATOR_ONLY > {out}; echo '{{\"k\": 5, \"n\": 10, \"t_plan\": 0.05, \"state\": \"moving\"}}' "
                   f"> {prog}; sleep 0.4; echo RESULT '{{\"ok\": true, \"why\": \"played\"}}'; echo")
    c.boot_gate()
    gate.heartbeat()
    assert all(x["ok"] for x in b.checks(good, good.spec) if x["name"] not in ("cleared",))
    ws.sent.clear()
    cmd({"cmd": "skill_play", "run": good.id, "spec": good.spec})
    assert not refused(ws, "skill_play") and out.read_text().strip() == "1"  # the player's RealG2: the class speeds
    lines = [m.get("line", {}).get("msg", "") for m in ws.sent]
    assert any("FAST SPEED (operator only)" in x for x in lines) and any("at operator speed" in x for x in lines)
    assert any(m.get("t") == "skill_progress" and m["k"] == 5 for m in ws.sent)  # the page's ghost follows the plan
    c.settings["speed"] = "near"
    b.skill_cmd = f"echo $ROPLAY_OPERATOR_ONLY > {out}; echo RESULT '{{\"ok\": true}}'; echo"
    near = _passed_run(b, tmp_path)
    gate.heartbeat()
    ws.sent.clear()
    cmd({"cmd": "skill_play", "run": near.id, "spec": near.spec})
    assert out.read_text().strip() == "0", [m.get("line", {}).get("msg") for m in ws.sent]


def test_clearing_a_gesture_after_its_twin_run_is_explicit_and_logged(console, tmp_path):
    """skill_clear: who, when, at what speed, in the manifest's note and the ledger; the run's rehearsal stands (only
    real_ok changed); Play's 'cleared' check passes; taking it back works the same way."""
    import yaml

    from roplay.factory.planner.skill import PROFILE

    pytest.importorskip("mujoco")
    from test_factory_bench import _nod_manifest

    from roplay.factory.planner.stages import write_manifest

    c, ws, gate, cmd = console
    b = B.of(c)
    c.settings["speed"] = "near"
    f = tmp_path / "skill.yaml"
    write_manifest(f, _nod_manifest("s_nod"))
    r = _passed_run(b, tmp_path, real_ok=False)
    by = lambda: {x["name"]: x for x in b.checks(r, r.spec)}  # noqa: E731
    assert not by()["cleared"]["ok"]
    ws.sent.clear()
    cmd({"cmd": "skill_clear", "run": r.id, "spec": r.spec, "who": ""})
    assert refused(ws, "skill_clear")  # a name, or nothing
    fail = _passed_run(b, tmp_path, verdict="refused")
    ws.sent.clear()
    cmd({"cmd": "skill_clear", "run": fail.id, "spec": fail.spec, "who": "Kevin"})
    assert refused(ws, "skill_clear")  # only a run that passed
    ws.sent.clear()
    cmd({"cmd": "skill_clear", "run": r.id, "spec": r.spec, "who": "Kevin"})
    assert not refused(ws, "skill_clear")
    ver = yaml.safe_load(f.read_text())["verified_embodiments"][PROFILE]
    assert ver["real_ok"] is True and "cleared by Kevin" in ver["note"] and f"{B.robot_cap():g} rad/s" in ver["note"]
    led = [json.loads(x) for x in (tmp_path / "bench" / B.CLEARANCES).read_text().splitlines()]
    assert led[-1]["who"] == "Kevin" and led[-1]["ok"] and led[-1]["speed_rad_s"] == B.robot_cap()
    assert led[-1]["speed_mode"] == "near" and led[-1]["digest_before"] != led[-1]["digest_after"]
    assert r.digest == B.file_digest(str(f))  # the rehearsal still stands
    checks = by()
    assert checks["cleared"]["ok"] and checks["rehearsed"]["ok"], checks
    assert any(m.get("t") == "skill_clear" and m["who"] == "Kevin" for m in ws.sent)
    # cleared at NEAR: a faster rehearsal of it is not cleared
    c.settings["speed"] = "operator"
    fast = _passed_run(b, tmp_path, speed=B.robot_cap() * 2)
    fast.digest = B.file_digest(str(f))
    assert not {x["name"]: x for x in b.checks(fast, fast.spec)}["cleared"]["ok"]
    # taken back
    ws.sent.clear()
    cmd({"cmd": "skill_clear", "run": r.id, "spec": r.spec, "who": "Kevin", "ok": False})
    assert yaml.safe_load(f.read_text())["verified_embodiments"][PROFILE]["real_ok"] is False
    assert not by()["cleared"]["ok"]
