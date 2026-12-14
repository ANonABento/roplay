"""Console v2 M11 (plan console_redesign_1213 f1 Rally; user Q38/39: a Rally layout in Live, stages started by script):
the rally status contract (roplay/runtime/g2/rally_status.py) and the console's rally desk (console/rallydesk.py).
Summaries are written by the stage script's own `report` (scripts/play_rally_robot.py, read, not changed), so the
console is tested on the real format. No robot, no twin."""

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
from test_console_server import console  # noqa: E402,F401

from roplay.runtime.g2 import rally_status as RS  # noqa: E402
from roplay.runtime.g2.console import fake_rally, rallydesk  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def stage_script(data, monkeypatch):
    monkeypatch.setenv("ROPLAY_DATA", str(data))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("play_rally_robot", None)
    import play_rally_robot as stage
    return stage


def write_run(stage, name, ok_lines):
    d = stage.out_dir(name)
    stage.report(d, {k: stage.line(1, "x", ok) for k, ok in ok_lines.items()}, {"note": "test"})
    return d


def test_the_publisher_is_rate_limited_and_keeps_the_newest_track(tmp_path):
    clock = [100.0]
    pub = RS.Publisher("glide", "run1", env={RS.ENV: str(tmp_path / "rally.json")}, clock=lambda: clock[0])
    for i in range(RS.BALL_KEEP + 10):
        pub.ball(100 + i / 30, (i * 0.01, 0, 0.3))
    pub.offer(state="running", step="glide to ready")
    pub.offer(state="holding")  # within PERIOD_S: not written
    pub.writer.wait_idle()
    d = RS.read(str(tmp_path / "rally.json"))
    assert d["state"] == "running" and d["stage"] == "glide" and len(d["ball"]["track"]) == RS.BALL_KEEP
    assert d["ball"]["track"][-1][1] == pytest.approx((RS.BALL_KEEP + 9) * 0.01)
    clock[0] += RS.PERIOD_S
    pub.refuse("paddle 5 cm under its clearance")  # forced
    pub.writer.wait_idle()
    d = RS.read(str(tmp_path / "rally.json"))
    assert d["state"] == "holding" and d["refused"][-1]["why"].startswith("paddle")
    assert RS.fresh(d, clock[0]) and not RS.fresh(d, clock[0] + RS.FRESH_S + 1)
    assert RS.Publisher("x", env={RS.ENV: "0"}).writer is None  # switched off: nothing written


def test_runs_read_the_stage_scripts_own_summaries(tmp_path, monkeypatch):
    stage = stage_script(tmp_path, monkeypatch)
    write_run(stage, "check", {"stereo_lens": True, "head_depth": True})
    time.sleep(1.05)  # (a run dir is named by the second)
    write_run(stage, "glide", {"stop: person": False, "watch_ready": True})
    runs = RS.runs(str(tmp_path))
    assert [r["stage"] for r in runs] == ["glide", "check"]
    assert runs[0]["pass"] is False and runs[0]["failed"] == ["stop: person"] and runs[1]["pass"] is True
    s = RS.summary(tmp_path / RS.RUNS_DIR / runs[0]["name"])
    assert s["lines"]["stop: person"] == {"value": 1, "need": "x", "ok": False} and s["extra"] == {"note": "test"}
    assert RS.stage_of("20261214_101500_glide_2") == "glide" and RS.stage_of("20261214_101500_live_twin") == "live_twin"


def test_a_failed_stage_and_a_gate_refusal_reach_every_page(console, tmp_path, monkeypatch):
    c, ws, gate, run = console
    other = type(ws)()
    c.clients.add(other)
    stage = stage_script(c.data, monkeypatch)
    write_run(stage, "check", {"stereo_lens": True})  # before the console looked: history
    desk = rallydesk.RallyDesk(c, env={RS.ENV: str(tmp_path / "rally.json")})
    asyncio.run(desk.tick())
    time.sleep(1.05)
    write_run(stage, "glide", {"stop: person": False, "min_table_clear_m": True})
    desk.runs_at = 0
    pub = RS.Publisher("glide", env={RS.ENV: str(tmp_path / "rally.json")})
    pub.offer(force=True, state="running")
    pub.writer.wait_idle()
    asyncio.run(desk.tick())  # (the first status read is history)
    pub.refuse("paddle 5 cm under its clearance")
    pub.writer.wait_idle()
    asyncio.run(desk.tick())
    for page in (ws, other):
        ev = [m for m in page.sent if m.get("t") == "event" and m.get("kind") == "refusal" and m.get("source") == "rally"]
        assert [e["cmd"] for e in ev] == ["rally_glide", "rally_glide"]
        assert ev[0]["why"] == "glide NOT PASSED (1 of 2 lines): stop: person" and "runbook" in ev[0]["fix"]["label"]
        assert ev[1]["why"] == "the rally's gate refused: paddle 5 cm under its clearance"
    v = [m for m in ws.sent if m.get("t") == "rally"][-1]
    assert v["live"] and v["stage"] == "glide" and [r["stage"] for r in v["runs"]] == ["glide", "check"]


def test_the_fake_stage_publishes_and_writes_a_real_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("ROPLAY_GATE_DIR", str(tmp_path))
    monkeypatch.setenv(RS.ENV, str(tmp_path / "rally.json"))
    from roplay.runtime.g2 import motion_gate
    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    sys.modules.pop("play_rally_robot", None)
    assert fake_rally.main(["--data", str(tmp_path), "--points", "1", "--secs-per-point", "0.6", "--fail"]) == 0
    d = RS.read(str(tmp_path / "rally.json"))
    assert d["state"] == "done" and d["stroke"]["zone"] == "forehand" and len(d["stroke"]["plan"]) > 2
    assert d["ball"]["track"] and all(len(p) == 4 for p in d["ball"]["track"])
    r = RS.runs(str(tmp_path))[0]
    assert r["stage"] == "zone" and not r["pass"] and "stop: person" in r["failed"]
    s = json.loads((tmp_path / RS.RUNS_DIR / r["name"] / "summary.json").read_text())
    assert s["fake"] is True


def test_tally_counts_what_a_player_cares_about(tmp_path):
    """Polish 12-14 #8: from a run's summary.json `points` (the zone stage's rows): returns / balls (fair shots only), the
    rallies (consecutive returns, or a row's own `rally`), the best and the last, the last miss and why."""
    from roplay.runtime.g2 import rally_status as RS

    rows = [{"outcome": "blocked", "hit": True}, {"outcome": "blocked", "hit": True},
            {"outcome": "aborted", "abort": "person", "hit": None},  # no fair shot: not a ball
            {"outcome": "passed", "notes": "the ball passed wide", "hit": False}, {"outcome": "blocked", "hit": True}]
    assert RS.tally(rows) == {"balls": 4, "returns": 3, "best": 2, "streak": 1, "last_miss": "the ball passed wide"}
    assert RS.tally([{"returned": False, "hit": True, "outcome": "aborted", "abort": "net"}])["last_miss"] == "aborted: net"
    assert RS.tally([{"rally": 1, "returned": True}, {"rally": 1, "returned": True}, {"rally": 2, "returned": True}])["best"] == 2
    assert RS.tally(4) is None and RS.tally([]) is None and RS.tally([{"ended": "boom"}]) is None
    d = tmp_path / "ping_pong" / "20261214_101500_zone"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"pass": True, "lines": {}, "points": rows}))
    run = RS.runs(str(tmp_path))[0]
    assert run["tally"]["returns"] == 3 and run["title"] is None
