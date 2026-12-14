"""Console v2 M11 (plan console_redesign_1213 f6; user Q40: start / retry / cancel twin and GPU jobs, never on the Thor):
the console's factory desk (console/factorydesk.py) runs the factory's own CLI (scripts/factory/job.py, unchanged) on
real stub jobs. No robot."""

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
from test_console_server import console  # noqa: E402,F401

from roplay.runtime.g2.console import factorydesk as FD  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "scripts" / "factory" / "example_stack_cups.json"


def new_job(root, job_id):
    subprocess.run([sys.executable, str(FD.JOB_CLI), "--root", str(root), "new", str(SPEC), "--id", job_id], check=True,
                   capture_output=True)


def desk_of(c, root):
    c.factorydesk = FD.FactoryDesk(c, str(root))
    return c.factorydesk


def events(ws, kind, **match):
    return [m for m in ws.sent if m.get("t") == "event" and m.get("kind") == kind and all(m.get(k) == v for k, v in match.items())]


async def run_until_idle(c, m, ws, secs=20.0):
    await c.command(ws, m)
    t0 = time.monotonic()
    while c.factorydesk.runs and time.monotonic() - t0 < secs:
        await asyncio.sleep(0.1)
    if c.factorydesk._task is not None:
        await asyncio.wait_for(c.factorydesk._task, secs)


def test_on_the_thor_every_run_is_refused_to_every_page(console, tmp_path, monkeypatch):
    c, ws, gate, run = console
    other = type(ws)()
    c.clients.add(other)
    desk_of(c, tmp_path / "factory")
    monkeypatch.setattr(FD, "on_thor", lambda: True)
    run({"cmd": "factory_run", "job": "t1"})
    for page in (ws, other):
        r = events(page, "refusal", source="factory")
        assert len(r) == 1 and r[0]["why"].startswith("the Thor never runs factory jobs") and "desktop or the Mac" in r[0]["fix"]["label"]
    assert not c.factorydesk.runs
    assert c.factorydesk.msg()["allowed"] is False


def test_a_run_goes_to_the_end_and_says_so(console, tmp_path, monkeypatch):
    c, ws, gate, run = console
    root = tmp_path / "factory"
    new_job(root, "t1")
    desk_of(c, root)
    monkeypatch.setattr(FD, "on_thor", lambda: False)
    asyncio.run(run_until_idle(c, {"cmd": "factory_run", "job": "t1"}, ws))
    st = events(ws, "state", what="factory")
    assert [e["now"] for e in st] == ["running", "done"] and st[-1]["why"].startswith("t1: done")
    assert (root / "t1" / FD.RUN_LOG).read_text().count("console run: ") == 1
    assert not (root / "t1" / "run.lock").exists()
    run({"cmd": "factory_run", "job": "nope"})
    assert events(ws, "refusal", source="factory")[-1]["why"].startswith("no factory job 'nope'")


def test_one_run_at_a_time_and_cancel_stops_it(console, tmp_path, monkeypatch):
    c, ws, gate, run = console
    root = tmp_path / "factory"
    for j in ("a1", "a2"):
        new_job(root, j)
    slow = tmp_path / "slow_job.py"  # the CLI's shape, slow: holds the job's lock like the runner, then sleeps
    slow.write_text("import os, sys, time, pathlib\n"
                    "d = pathlib.Path(sys.argv[sys.argv.index('--root') + 1]) / sys.argv[sys.argv.index('run') + 1]\n"
                    "(d / 'run.lock').write_text(str(os.getpid()))\n"
                    "time.sleep(60)\n")
    monkeypatch.setattr(FD, "JOB_CLI", slow)
    monkeypatch.setattr(FD, "CANCEL_GRACE_S", 2.0)
    monkeypatch.setattr(FD, "on_thor", lambda: False)
    desk_of(c, root)

    async def go():
        await c.command(ws, {"cmd": "factory_run", "job": "a1"})
        await asyncio.sleep(0.5)
        assert "a1" in c.factorydesk.runs and (root / "a1" / "run.lock").exists()
        await c.command(ws, {"cmd": "factory_run", "job": "a1"})  # again: refused
        await c.command(ws, {"cmd": "factory_run", "job": "a2"})  # another: one at a time
        await c.command(ws, {"cmd": "factory_cancel", "job": "a1"})
        t0 = time.monotonic()
        while c.factorydesk.runs and time.monotonic() - t0 < 10:
            await asyncio.sleep(0.1)
        await asyncio.wait_for(c.factorydesk._task, 10)
    asyncio.run(go())
    why = [e["why"] for e in events(ws, "refusal", source="factory")]
    assert why[0].startswith("job a1 is already running here") and why[1].startswith("another factory run is going (a1)")
    st = events(ws, "state", what="factory")
    assert [e["now"] for e in st] == ["running", "stopped"]
    assert not (root / "a1" / "run.lock").exists()  # the killed runner's lock was cleared


def test_runs_can_be_switched_off_but_never_on_on_the_thor(monkeypatch):
    monkeypatch.setattr(FD, "on_thor", lambda: False)
    assert FD.runs_block({}) is None
    assert "off on this console" in FD.runs_block({FD.RUNS_ENV: "off"})
    monkeypatch.setattr(FD, "on_thor", lambda: True)
    assert FD.runs_block({FD.RUNS_ENV: "on"}) == FD.THOR_WHY
