"""Robot -> Settings (plan console_redesign_1213 M2): every setting the robot runs with has a control, says when it
applies, persists, and reaches the session; a bad value is a refusal every page sees, pointing at Settings; the
vendor's contact detection comes back read-only through the feed."""

import asyncio
import json
import os

import pytest

aiohttp = pytest.importorskip("aiohttp")
from test_console_server import console  # noqa: E402,F401

from roplay.runtime.g2.console import server as S  # noqa: E402


def last(ws, t):
    return [m for m in ws.sent if m.get("t") == t][-1]


@pytest.mark.parametrize("key,good,bad", [("speed", "near", "fast"), ("ready_plans", "on", "maybe"),
                                          ("nav_speed", "vendor", "warp")])
def test_set_each_robot_setting_persists_and_reaches_every_page(console, tmp_path, key, good, bad):
    c, ws, gate, run = console
    run({"cmd": "set", "key": key, "value": bad})
    r = [m for m in ws.sent if m.get("t") == "event" and m["kind"] == "refusal"][-1]
    assert r["cmd"] == "set" and key in r["why"] and r["fix"]["page"] == "robot/settings"
    assert c.settings[key] == S.SETTINGS[key]
    run({"cmd": "set", "key": key, "value": good})
    assert c.settings[key] == good and last(ws, "setup")["settings"][key] == good  # every page's strip, at once
    assert json.load(open(tmp_path / "console.json"))[key] == good
    c2 = S.Console(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(tmp_path))
    assert c2.settings[key] == good  # a restart keeps it


def test_every_setting_says_what_it_is_and_when_it_applies(console):
    c, ws, gate, run = console
    m = c.setup_msg()
    assert set(m["info"]) == set(S.SETTINGS)
    for k, inf in m["info"].items():
        assert inf["label"] and inf["applies"] and set(inf["applies"]) <= {S.NEXT_SESSION, S.NEXT_PLAY, S.NOW}, k
    assert m["info"]["speed"]["choices"] == list(S.SPEEDS) and m["info"]["nav_speed"]["choices"] == list(S.NAV_SPEEDS)
    assert m["contact"]["need"] >= 1 and m["contact"]["names"][m["contact"]["need"]] == "medium"


def test_the_base_speed_reaches_the_session_through_its_env(console, monkeypatch, tmp_path):
    c, ws, gate, run = console
    seen = {}

    def fake_run(argv, **kw):
        seen.update(kw.get("env") or {})
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(S.subprocess, "run", fake_run)
    run({"cmd": "set", "key": "nav_speed", "value": "vendor"})
    c.live_sh("status")
    assert seen[S.NAV_SPEED_ENV] == "vendor"


def test_the_fake_feed_reads_back_contact_detection(monkeypatch):
    from roplay.runtime.g2.console import feed

    monkeypatch.delenv("ROPLAY_FAKE_CONTACT", raising=False)
    src = feed.FakeSource.__new__(feed.FakeSource)
    p = src.power()
    assert p["contact"]["enabled"] is False and p["contact"]["sensitivity"] == 3  # off after a boot, as the robot read
    monkeypatch.setenv("ROPLAY_FAKE_CONTACT", "on:2:10")
    assert src.power()["contact"] == {**src.power()["contact"], "enabled": True, "sensitivity": 2, "checkout_timeout_ms": 10}


def test_the_gdk_feed_reads_contact_at_most_every_contact_every(monkeypatch):
    from roplay.runtime.g2.console import feed

    calls = []

    class Cfg:
        is_enabled, sensitivity, checkout_timeout_ms = True, 2, 10

    class Robot:
        def get_collision_detection_config(self):
            calls.append(1)
            return Cfg()

    src = feed.GdkSource.__new__(feed.GdkSource)
    src.robot = Robot()
    t = [1000.0]
    monkeypatch.setattr(feed.time, "time", lambda: t[0])
    a = src.contact()
    t[0] += feed.CONTACT_EVERY / 2
    b = src.contact()
    t[0] += feed.CONTACT_EVERY
    src.contact()
    assert a == b and a["enabled"] and a["sensitivity"] == 2 and len(calls) == 2
