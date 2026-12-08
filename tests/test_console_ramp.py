"""Console robot-day additions: look timing (eyes stages + the rehearsal's plan / rehearse, in the log and on
/looks), the speed pill (profile cap, the near / clear status file), and the Ramp checklist (/ramp: read
from the logs; /ramp/note: the operator's notes, the only thing it writes). None of it can move the robot:
the motion gate is the same before and after every call."""

import asyncio
import json
import logging
import os
import re
from pathlib import Path

import pytest

aiohttp = pytest.importorskip("aiohttp")
REPO = Path(__file__).resolve().parents[1]


# ---- look timing ---------------------------------------------------------------------------------------
def test_look_times_groups_the_eyes_stages():
    from roplay.perception.eyes.timing import group_of, look_times, times_line

    stages = {"capture": 3.0, "seg_load": 0.5, "frames": 1.0, "scene_load": 0.2, "scene_cloud": 0.3,
              "objects_encode": 2.0, "objects_masks": 1.0, "objects_fuse": 0.4, "vlm_check": 0.1, "find": 4.0,
              "vlm_physics": 0.5, "side_looks": 0.0, "tabletop_items": 0.2, "fail_safe": 0.1, "write_look": 0.3,
              "write_marked": 0.2, "new_thing": 0.05}
    assert group_of("objects_sweep") == "fit" and group_of("objects_encode") == "segment" and group_of("zzz") == "other"
    t = look_times(stages, total=15.0)
    assert t["capture"] == 3.0 and t["scene"] == 1.5 and t["segment"] == 3.5 and t["find"] == 4.6
    assert t["fit"] == 0.7 and t["write"] == 0.5 and t["total"] == 15.0
    assert t["other"] == pytest.approx(0.05 + 15.0 - 13.85, abs=0.01)  # new_thing + what the stages do not cover
    line = times_line(t)
    assert line.startswith("capture=3.00 scene=1.50 segment=3.50 find=4.60 fit=0.70 write=0.50") and "total=15.00" in line


def test_read_look_times_new_and_old_looks(tmp_path):
    from roplay.perception.eyes.timing import read_look_times

    new = tmp_path / "20261206_100000"
    (new / "20261206_100003_001_look").mkdir(parents=True)
    (new / "raw").mkdir()
    (new / "raw" / "look.json").write_text(json.dumps({"t": 1.0}))  # the capture record: never the look
    (new / "20261206_100003_001_look" / "result.json").write_text(json.dumps(
        {"secs": 9.9, "stages": {"capture": 2.0, "find": 3.0}, "stages_total": 6.0}))
    t = read_look_times(str(new))
    assert t["capture"] == 2.0 and t["find"] == 3.0 and t["total"] == 6.0 and t["other"] == 1.0
    old = tmp_path / "20261205_171028"  # 12-05: look.json timings (scene_* / objects_*) and result.json secs only
    (old / "20261205_171114_567_look").mkdir(parents=True)
    (old / "20261205_171114_567_look" / "look.json").write_text(json.dumps({"timings": {"scene_load": 25.9, "objects_encode": 0.8}}))
    (old / "20261205_171114_567_look" / "result.json").write_text(json.dumps({"secs": 46.5}))
    t = read_look_times(str(old))
    assert t["scene"] == 25.9 and t["segment"] == 0.8 and t["capture"] is None and t["total"] == 46.5
    assert read_look_times(str(tmp_path / "nothing")) is None


def test_eyes_log_stages_line_parses_in_the_console(tmp_path, caplog):
    from roplay.runtime.g2.console import voicelog
    from roplay.runtime.g2.eyes_look import LookResult, log_stages

    d = tmp_path / "20261206_101500"
    (d / "20261206_101504_001_look").mkdir(parents=True)
    (d / "scene.yaml").write_text("items: []\n")
    (d / "20261206_101504_001_look" / "result.json").write_text(json.dumps(
        {"stages": {"capture": 3.1, "objects_encode": 2.0, "find": 1.5, "objects_bin": 0.5}, "stages_total": 7.5}))
    with caplog.at_level(logging.INFO, logger="roplay.voice"):
        t = log_stages(LookResult("chosen", "the cube", scene=str(d / "scene.yaml"), chosen="obj_1", secs=8.0))
    assert t["capture"] == 3.1
    line = [r.getMessage() for r in caplog.records if "stages" in r.getMessage()][-1]
    assert line == "[voice] eyes    stages capture=3.10 segment=2.00 find=1.50 fit=0.50 other=0.40 total=7.50 look=20261206_101500"
    p = voicelog.parse("2026-12-06 10:15:12,345 " + line)
    assert p["lvl"] == "info" and p["ev"] == {"k": "look_times", "look": "20261206_101500", "times": {
        "capture": 3.1, "segment": 2.0, "find": 1.5, "fit": 0.5, "other": 0.4, "total": 7.5}}
    assert log_stages(LookResult("error", "x", why="no scene")) is None  # nothing written: no line


def test_rehearsal_timing_line_parses_in_the_console(caplog):
    from roplay.runtime.g2.console import voicelog
    from roplay.runtime.g2.rehearsed import _timing_line

    with caplog.at_level(logging.INFO, logger="roplay.voice"):
        t = _timing_line("obj_3", True, {"wall_s": 9.0, "plan_s": 3.25, "rehearse_s": 5.75, "plan_n": 2, "tries": 2}, 9.4)
    assert t == {"plan_s": 3.25, "rehearse_s": 6.15, "total_s": 9.4, "tries": 2}
    line = caplog.records[-1].getMessage()
    assert line == "[voice] arm     rehearsal obj_3 PASS plan=3.25 rehearse=6.15 total=9.40 tries=2"
    p = voicelog.parse("2026-12-06 10:16:00,000 " + line)
    assert p["lvl"] == "info"
    assert p["ev"] == {"k": "rehearse_times", "item": "obj_3", "ok": True, "plan": 3.25, "rehearse": 6.15, "total": 9.4, "tries": 2}
    assert voicelog.event("voice", "[voice] arm     rehearsal obj_9 FAIL plan=0.00 rehearse=1.00 total=1.00 tries=3")["ok"] is False
    assert _timing_line("obj_1", False, None, 2.0) == {"plan_s": 0.0, "rehearse_s": 2.0, "total_s": 2.0, "tries": 1}


def test_time_plans_wraps_without_changing_answers():
    from roplay.sim.rehearse import _time_plans

    class GP:
        def plan(self, a, b=1):
            return a + b

    gp = GP()
    acc = _time_plans(gp)
    assert gp.plan(2, b=3) == 5 and gp.plan(1) == 2
    assert acc["n"] == 2 and acc["s"] >= 0.0
    got = _time_plans(object())  # no planner: nothing timed, nothing changed ("told": the speculation hook's flag)
    assert {k: got[k] for k in ("n", "s")} == {"n": 0, "s": 0.0}


# ---- speed ---------------------------------------------------------------------------------------------
def _arm_file(p, t, mode="near", cap=0.3, moving=False, op=False, watch=False, pid=None, **sp):
    classes = {"transit": {"vel_rad_s": min(1.0, cap)}, "approach": {"vel_rad_s": min(0.4, cap)},
               "contact": {"vel_rad_s": min(0.2, cap)}}
    p.write_text(json.dumps({"v": 1, "t": t, "pid": pid or os.getpid(), "who": "RealG2 run.py", "speed": {
        "mode": mode, "cap_rad_s": cap, "operator_only": op, "classes": classes, "link_limit_m_s": 0.5 if op else 0.25,
        "person": {"watch": watch, "state": "near" if watch else None,
                   "why": "no person watch: always people-near" if not watch else "someone 0.8 m from the arm"}, **sp},
        "lookahead": {"on": op, "mode": "uniform" if op else None}, "tracking": {"moving": moving}}))


def test_speed_status_comes_from_the_arm_process_not_the_consoles_env(tmp_path):
    """12-08 audit: the pill always showed control.max_joint_vel_rad_s (0.3) and read ROPLAY_OPERATOR_ONLY from the
    console's own env; speed_status.json had no producer. Now: the arm's own live status (arm_status.py), and with
    no arm process the profile's NEAR cap, saying so."""
    from roplay.runtime.g2.console.ramp import ArmStatus, Speed

    now = [1000.0]
    f = tmp_path / "arm_live.json"
    alive = {"v": True}
    arm = ArmStatus(str(f), clock=lambda: now[0], alive=lambda pid: alive["v"])
    s = Speed(str(tmp_path), env={"ROPLAY_OPERATOR_ONLY": "1"}, clock=lambda: now[0], arm=arm)
    st = s.status()  # no arm process: the profile's NEAR cap, whatever the console's env says
    assert st["cap_rad_s"] == 0.3 and st["source"] == "profile" and st["mode"] is None and st["operator_only"] is None
    assert "no arm process" in st["arm_note"]
    assert st["plan_vel_rad_s"] == pytest.approx(0.3 * min(st["vel_margin"], 0.97) * st["speed_scale"], abs=1e-3)
    assert st["last_run"] is None
    _arm_file(f, 999.5, mode="operator", cap=1.0, op=True)
    st = s.status()
    assert st["source"] == "arm" and st["cap_rad_s"] == 1.0 and st["mode"] == "operator" and st["operator_only"] is True
    assert st["classes_now"]["transit"]["vel_rad_s"] == 1.0 and st["link_limit_m_s"] == 0.5
    assert st["person_watch"] is False and st["lookahead"]["on"] is True
    assert st["updated_age_s"] == 0.5 and st["stale"] is False
    now[0] = 1010.0
    assert s.status()["stale"] is False  # idle: its mode holds as long as it runs
    _arm_file(f, 1007.0, moving=True)
    assert s.status()["stale"] is True  # said moving, nothing for 3 s
    _arm_file(f, 1009.0, mode="near", cap=0.3, watch=True)
    st = s.status()
    assert st["mode"] == "near" and st["person"] == "near" and st["person_watch"] is True and st["cap_rad_s"] == 0.3
    alive["v"] = False  # the process ended: back to the profile, saying so
    st = s.status()
    assert st["source"] == "profile" and "ended" in st["arm_note"]


def test_speed_env_scale_and_last_real_run(tmp_path):
    from roplay.runtime.g2.console.ramp import Speed

    (tmp_path / "a1").mkdir()
    (tmp_path / "a1" / "20261206_110000_obj_1.json").write_text(json.dumps({"t": "2026-12-06 11:00:00", "rehearsal": {}}))
    (tmp_path / "a1" / "20261206_100000_obj_2.json").write_text(json.dumps({"t": "2026-12-06 10:00:00", "real": {
        "ok": True, "safety": {"speed_cap_rad_s": 0.3, "top_speed_rad_s": 0.28, "tube_max_mrad": 7.0, "clipped_ticks": 0,
                               "violations": [], "stops": [], "ok": True}}}))
    st = Speed(str(tmp_path), env={"ROPLAY_SPEED_SCALE": "0.5"}).status()
    assert st["speed_scale"] == 0.5 and st["plan_vel_rad_s"] == pytest.approx(0.3 * 0.95 * 0.5, abs=1e-3)
    assert st["last_run"]["file"] == "a1/20261206_100000_obj_2.json" and st["last_run"]["top_speed_rad_s"] == 0.28


# ---- ramp ----------------------------------------------------------------------------------------------
@pytest.fixture
def day(tmp_path):
    a1, a4, a3 = tmp_path / "a1", tmp_path / "a4", tmp_path / "a3"
    for d in (a1, a4, a3, a4 / "drops"):
        d.mkdir()
    (a1 / "stop_test_20261206_090000.json").write_text(json.dumps({
        "t": "2026-12-06 09:00:00", "ok": True, "limit_ms": 400.0, "health_after": [],
        "stops": [{"kind": "pause", "halt_ms": 71.0, "travel_mrad": 13.0, "lag": 0.014}, {"kind": "stop", "halt_ms": 78.4, "travel_mrad": 6.6, "lag": 0.009}]}))

    def run(name, cap, tube, ok=True, viol=()):
        (a1 / name).write_text(json.dumps({"t": "2026-12-06 10:00:00", "item": "obj_1", "rehearsal": {"ok": True}, "real": {
            "ok": ok, "safety": {"speed_cap_rad_s": cap, "top_speed_rad_s": cap * 0.95, "tube_max_mrad": tube, "clipped_ticks": 0,
                                 "violations": list(viol), "stops": [], "ok": ok}}}))
    run("20261206_100000_obj_1.json", 0.3, 6.0)
    run("20261206_103000_obj_2.json", 0.4, 62.0)  # past the 50 mrad check line: passes, but "check"
    run("20261206_104000_obj_3.json", 0.5, 101.0, ok=False, viol=["left the rehearsed path: 101 mrad"])
    (a1 / "20261206_104000_obj_3.traj.json").write_text("{}")  # a sidecar: not a run
    run("20261205_100000_obj_9.json", 0.3, 100.5, ok=False, viol=["old day"])  # another day: not counted
    (a4 / "20261206_120000_live_real.json").write_text(json.dumps({"t": "2026-12-06 12:00:00", "real": True, "out": {"drops": [
        {"item": "obj_1", "word": "cube", "where": "bin", "why": "seen in the bin", "secs": 1.2,
         "frames": "/data/roplay/a4/drops/20261206_120100_obj_1.npz"},
        {"item": "obj_2", "where": "unchecked", "why": "no frame after the drop"}]},
        "safety_now": {"speed_cap_rad_s": 0.3, "top_speed_rad_s": 0.27, "tube_max_mrad": 8.0, "clipped_ticks": 0, "stops": []}}))
    (a4 / "drops" / "20261206_120100_obj_1.npz").write_bytes(b"x")
    (a3 / "grips.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"t": "2026-12-06 12:01:00", "source": "robot", "item": "obj_1", "grip": "r:side50", "result": "held", "gap_m": 0.081},
        {"t": "2026-12-06 12:05:00", "source": "twin", "item": "obj_1", "grip": "r:top", "result": "slipped"},  # not the robot's
        {"t": "2026-12-06 12:09:00", "source": "robot", "item": "obj_2", "grip": "r:side25", "result": "slipped"}]) + "\n")
    return tmp_path


def _local(data):
    return lambda p: str(data) + p[len("/data/roplay"):] if isinstance(p, str) and p.startswith("/data/roplay") else p


def test_ramp_reads_each_step_from_the_logs(day):
    from roplay.runtime.g2.console.ramp import Ramp

    st = Ramp(str(day), repo=None, local_path=_local(day)).status()
    assert st["day"] == "20261206" and "20261205" in st["days"]
    s = {x["id"]: x for x in st["steps"]}
    assert [x["id"] for x in st["steps"]] == ["deploy", "speed_0.3", "speed_0.4", "speed_0.5", "speed_0.75", "speed_1",
                                              "drops", "grips"]  # (runbook M's steps; 0.4 from the logs)
    assert s["deploy"]["auto"] == "none" and "replay" in s["deploy"]["why"]
    assert s["speed_0.3"]["auto"] == "pass" and s["speed_0.3"]["braking"] == "pass" and len(s["speed_0.3"]["runs"]) == 2
    assert s["speed_0.3"]["stops"][0]["halt_ms_max"] == 78.4
    assert s["speed_0.4"]["auto"] == "partial" and s["speed_0.4"]["lag"] == "warn"  # no stop test at 0.4 yet
    assert s["speed_0.5"]["auto"] == "fail" and s["speed_0.5"]["runs"][0]["violations"]
    assert s["drops"]["auto"] == "partial" and s["drops"]["rows"][0]["frames_here"] is True
    assert s["drops"]["frames"] == ["20261206_120100_obj_1.npz"]
    assert s["grips"]["auto"] == "partial" and [r["result"] for r in s["grips"]["rows"]] == ["held", "slipped"]
    old = {x["id"]: x for x in Ramp(str(day), repo=None).status("20261205")["steps"]}
    assert old["speed_0.3"]["auto"] == "fail" and old["grips"]["auto"] == "none"


def test_ramp_deploy_check_reads_the_checkout():
    from roplay.runtime.g2.console.ramp import Ramp

    d = Ramp("/nonexistent", repo=str(REPO)).deploy()
    assert d["verdict"] in ("pass", "fail")
    assert [r["what"] for r in d["rows"]] == ["code", "uncommitted edits", "twin model"]
    assert Ramp("/nonexistent", repo="/").deploy()["verdict"] == "none"  # not a checkout


def test_ramp_notes_override_and_keep_history(day):
    from roplay.runtime.g2.console.ramp import Ramp

    r = Ramp(str(day), repo=None)
    r.add_note("20261206", "speed_0.5", "skip", "tube stop at the wrist: retry after the accel measurement", now=1.0)
    r.add_note("20261206", "speed_0.5", "fail", "100 mrad at joint 6", now=2.0)
    s = {x["id"]: x for x in r.status("20261206")["steps"]}
    assert s["speed_0.5"]["verdict"] == "fail" and s["speed_0.5"]["auto"] == "fail"
    assert s["speed_0.5"]["note"]["text"] == "100 mrad at joint 6" and s["speed_0.5"]["note"]["history"][0]["verdict"] == "skip"
    r.add_note("20261206", "grips", "pass", "side25 slip expected (12-05 pair)")
    assert {x["id"]: x for x in r.status("20261206")["steps"]}["grips"]["verdict"] == "pass"
    for bad in (("2026", "grips", "pass", ""), ("20261206", "../x", "pass", ""), ("20261206", "grips", "great", "")):
        with pytest.raises(ValueError):
            r.add_note(*bad)
    with pytest.raises(PermissionError):
        Ramp(str(day), repo=None, writable=False).add_note("20261206", "grips", "pass", "")
    assert json.loads((day / "ramp_notes.json").read_text())["20261206"]["grips"]["verdict"] == "pass"


# ---- the server: /ramp, /ramp/note, /looks times, health speed; the gate never changes ------------------
@pytest.fixture
def server(day, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console.server import make_app

    monkeypatch.setattr(motion_gate, "DIR", str(day))
    eyes = day / "eyes" / "20261206_115900"
    (eyes / "20261206_115905_001_look").mkdir(parents=True)
    (eyes / "scene.yaml").write_text("# eyes_scene.py 20261206_115900: 'the cube' -> obj_1. Robot frame, metres.\nitems: []\n")
    (eyes / "20261206_115905_001_look" / "result.json").write_text(json.dumps({"stages": {"capture": 2.5, "find": 4.0}, "stages_total": 8.0}))
    (day / "a1" / "20261206_120000_obj_1.json").write_text(json.dumps({
        "t": "2026-12-06 12:00:00", "item": "obj_1", "scene_file": str(eyes / "scene.yaml"),
        "rehearsal": {"ok": True, "timing": {"wall_s": 9.0, "plan_s": 2.0, "rehearse_s": 7.0, "tries": 1}}}))
    return make_app(str(day / "none.log"), "http://127.0.0.1:9", data=str(day)), motion_gate


def _serve(app, fn):
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        async with TestClient(TestServer(app)) as cl:
            return await fn(cl)
    return asyncio.run(go())


def test_server_ramp_and_note_never_touch_the_gate(server, day):
    app, gate = server
    gate.stop("test: latched")
    before = gate.state()

    async def fn(cl):
        r = await cl.get("/ramp?day=20261206")
        st = await r.json()
        ok = await cl.post("/ramp/note", json={"day": "20261206", "step": "drops", "verdict": "pass", "text": "both landed"})
        evil = await cl.post("/ramp/note", json={"day": "20261206", "step": "drops", "verdict": "fail"},
                             headers={"Origin": "http://evil.example"})
        bad = await cl.post("/ramp/note", json={"day": "20261206", "step": "drops", "verdict": "maybe"})
        st2 = await (await cl.get("/ramp?day=20261206")).json()
        return st, ok.status, evil.status, bad.status, st2

    st, ok, evil, bad, st2 = _serve(app, fn)
    assert st["writable"] is True and st["steps"][0]["id"] == "deploy"
    assert (ok, evil, bad) == (200, 403, 400)
    assert {x["id"]: x for x in st2["steps"]}["drops"]["verdict"] == "pass"
    assert gate.state() == before  # nothing here opens, closes or changes the motion gate


def test_server_looks_carry_stage_times_and_the_rehearsal_split(server):
    app, _ = server

    async def fn(cl):
        rows = await (await cl.get("/looks")).json()
        one = await (await cl.get("/looks/20261206_115900")).json()
        return rows, one

    rows, one = _serve(app, fn)
    assert rows[0]["times"]["capture"] == 2.5 and rows[0]["times"]["total"] == 8.0
    assert one["times"]["find"] == 4.0
    assert one["runs"][0]["timing"] == {"plan_s": 2.0, "rehearse_s": 7.0, "total_s": 9.0, "tries": 1}


def test_health_tick_sends_the_speed_only_with_a_page_open(server):
    app, _ = server
    c = app["console"]

    class WS:
        def __init__(self):
            self.sent = []

        async def send_str(self, s):
            self.sent.append(json.loads(s))

    async def tick():
        await c.health_tick()
    c.health.poll = lambda watched=True: {"procs": {"voice": False}}
    asyncio.run(tick())
    assert "speed" not in c.last_health
    ws = WS()
    c.clients.add(ws)
    asyncio.run(tick())
    h = [m for m in ws.sent if m.get("t") == "health"][-1]
    assert h["speed"]["cap_rad_s"] == 0.3 and h["speed"]["source"] == "profile"


def test_the_arm_status_reaches_the_pill_and_the_page(server, day):
    """The arm process's live status: the health message's speed says what the arm runs (source arm), and the page
    gets the whole status as {"t": "arm"} (arm_loop, 4 Hz while it changes); with no page open nothing is sent."""
    app, gate = server
    c = app["console"]
    from roplay.runtime.g2.console.ramp import ArmStatus

    f = day / "arm_live.json"
    c.arm = c.speed.arm = ArmStatus(str(f))
    import time as _t

    _arm_file(f, _t.time(), mode="operator", cap=1.0, op=True, moving=True)

    class WS:
        def __init__(self):
            self.sent = []

        async def send_str(self, s):
            self.sent.append(json.loads(s))

    ws = WS()
    c.clients.add(ws)
    c.health.poll = lambda watched=True: {"procs": {"voice": False}}

    async def go():
        await c.health_tick()
        t = asyncio.create_task(c.arm_loop())
        await asyncio.sleep(0.1)
        t.cancel()
    before = gate.state()
    asyncio.run(go())
    h = [m for m in ws.sent if m.get("t") == "health"][-1]
    assert h["speed"]["source"] == "arm" and h["speed"]["cap_rad_s"] == 1.0 and h["speed"]["mode"] == "operator"
    a = [m for m in ws.sent if m.get("t") == "arm"][-1]["arm"]
    assert a["speed"]["mode"] == "operator" and a["alive"] is True and a["tracking"]["moving"] is True
    assert gate.state() == before  # read-only


def test_replay_serves_ramp_read_only(day):
    from roplay.runtime.g2.console.replay import make_replay_app

    async def fn(cl):
        st = await (await cl.get("/ramp")).json()
        note = await cl.post("/ramp/note", json={"day": "20261206", "step": "drops", "verdict": "pass"})
        return st, note.status

    st, status = _serve(make_replay_app(str(day)), fn)
    assert st["writable"] is False and st["day"] == "20261206"
    assert {x["id"]: x for x in st["steps"]}["drops"]["rows"][0]["frames_here"] is True  # /data/roplay mapped to the copy
    assert status == 403 and not (day / "ramp_notes.json").exists()


def test_ramp_page_sends_no_commands():
    """The Ramp screen and its data module reach the server by GET /ramp and POST /ramp/note only: no socket,
    no store send, nothing from the safety module."""
    src = REPO / "console_app" / "src"
    for f in (src / "ramp.ts", src / "components" / "Ramp.tsx", src / "speed.ts", src / "timing.ts",
              src / "components" / "StageBar.tsx"):
        text = f.read_text()
        assert not re.search(r"from '\.\./(link|safety|feed)'|from '\./(link|safety|feed)'|WebSocket|\bsend\(|press\(", text), f
        assert set(re.findall(r"fetch\('([^'?]+)", text)) <= {"/ramp", "/ramp/note"}, f
