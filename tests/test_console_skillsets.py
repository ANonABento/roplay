"""Console v2 M6b (plan console_redesign_1213 f8): the console's side of skill sets (console/skillview.py) -- the set
handed to the voice process at Start session is the set shown, the session's offered / refused lines become the
session's `skills_offered` and a refusal event to every page (source brain, with its fix), edits from a page, the GET
routes. No robot, no voice process (live.sh stubbed, the log lines fed)."""

import asyncio
import json
import time

import pytest

pytest.importorskip("aiohttp")
from test_console_server import _flow_rig, console, refused  # noqa: E402,F401
from test_console_v3 import app  # noqa: E402,F401

from roplay import skillsets as S  # noqa: E402
from roplay.runtime.g2.console import voicelog  # noqa: E402


def _line(msg):
    return voicelog.parse(time.strftime("%Y-%m-%d %H:%M:%S") + ",500 " + msg)


def test_the_voice_lines_parse():
    ev = _line('[voice] skillset {"refused": "gesture:gangnam", "side": "persona", "tool": "act", "why": "x"}')["ev"]
    assert ev == {"k": "skillset", "refused": "gesture:gangnam", "side": "persona", "tool": "act", "why": "x"}
    assert _line('[voice] skillset {"offered": {"gestures": ["wave"]}}')["ev"]["offered"] == {"gestures": ["wave"]}
    assert _line("[voice] skillset not json")["ev"] is None


def test_start_session_hands_the_voice_the_set_shown(console, monkeypatch):
    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    c.personas = [{"id": "mateo"}, {"id": "rookie"}]
    c.boot_gate()
    S.edit(c.data, "persona", "mateo", add=["gangnam"], current=list(S.SAFE_DEFAULT))
    run({"cmd": "golive", "persona": "mateo", "scenario": "social", "arm": "twin"})
    a = list(calls[-1])
    path = a[a.index("--skill-set") + 1]
    got = S.SessionSet.from_dict(json.load(open(path)))
    assert got.persona == "mateo" and got.scenario == "social"
    assert got.gestures(["wave", "gangnam", "shake_head"]) == ["wave", "gangnam"]
    view = __import__("roplay.runtime.g2.console.skillview", fromlist=["view"]).view(c, "mateo", "social")
    assert set(got.gestures(view["catalog"]["gesture"] or [])) == {S.name_of(x) for x in view["effective"]["in"]
                                                                    if x.startswith("gesture:")}


def test_offered_and_refused_lines_reach_every_page(console, monkeypatch):
    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    other = type(ws)()
    c.clients.add(other)
    c.boot_gate()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    feed('[voice] skillset {"offered": {"tools": ["act"], "gestures": ["wave", "nod"], "places": []}, "persona": "rookie"}')
    assert c.session_msg()["skills_offered"]["gestures"] == ["wave", "nod"]
    feed('[voice] skillset {"refused": "gesture:gangnam", "side": "persona", "tool": "act", "why": "gangnam is not in rookie\'s skill set"}')
    for page in (ws, other):
        ev = [m for m in page.sent if m.get("t") == "event" and m.get("kind") == "refusal" and m.get("source") == "brain"]
        assert ev and ev[-1]["why"] == "gangnam is not in rookie's skill set" and ev[-1]["cmd"] == "act"
        assert ev[-1]["fix"]["page"] == "setup/skills" and "persona" in ev[-1]["fix"]["label"]


def test_edits_from_a_page(console):
    c, ws, gate, run = console
    c.personas = [{"id": "mateo"}]
    run({"cmd": "skillset_edit", "side": "persona", "id": "mateo", "add": ["gangnam"], "watched": {"gangnam": False}})
    p = S.persona_side("mateo", c.data)
    assert p["source"] == "edited" and "gesture:gangnam" in p["allow"] and p["watched"] == {"gesture:gangnam": False}
    assert any(m.get("t") == "skillsets" and m["id"] == "mateo" for m in ws.sent)
    assert any(m.get("t") == "event" and m.get("kind") == "state" and m.get("what") == "skill_set" for m in ws.sent)
    run({"cmd": "skillset_edit", "side": "scenario", "id": "social", "remove": ["tool:follow"]})
    assert "tool:follow" not in S.scenario_side("social", c.data)["allow"]
    run({"cmd": "skillset_edit", "side": "persona", "id": "nobody", "add": ["wave"]})
    assert refused(ws, "skillset_edit")
    run({"cmd": "skillset_edit", "side": "persona", "id": "mateo", "reset": True})
    assert S.persona_side("mateo", c.data)["source"] == "default"


def test_the_get_routes(app):  # noqa: F811
    from aiohttp.test_utils import TestClient, TestServer

    a, data = app

    async def go():
        async with TestClient(TestServer(a)) as cl:
            pid = a["console"].personas[0]["id"]
            v = await (await cl.get(f"/skillsets?persona={pid}&scenario=social")).json()
            assert v["scenario"]["source"] == "config" and v["persona"]["allow"]
            assert {r["state"] for r in v["effective"]["rows"]} <= {"in", "removed_by_persona", "not_in_scenario", "unavailable"}
            assert (await cl.get("/skillsets?persona=nobody&scenario=social")).status == 404
            idx = await (await cl.get("/skillsets/index")).json()
            assert "social" in idx["gesture:*"]["scenario"]

    asyncio.run(go())


def test_unavailable_cards_say_their_real_reason_and_follow_the_nav_setting(console):
    """Polish 12-14 #7: `rest` without a saved start pose says so (not "not in the registry": the session never drives to
    a guessed pose); the nav tools follow the console's Navigation setting (the session's $ROPLAY_NAV), not this
    process's environment."""
    from roplay.runtime.g2.console import skillview

    c, ws, gate, run = console
    c.personas = [{"id": "mateo"}]
    c.settings["nav"] = "off"
    v = skillview.view(c, "mateo", "social")
    why = {r["id"]: r["why"] for r in v["effective"]["rows"]}
    if v["catalog"]["gesture"] is not None and not (c.poses() or {}).get(c.start_pose):
        assert why.get("gesture:rest") == skillview.REST_WHY
    assert "go_to" not in v["catalog"]["tool"]
    for r in v["effective"]["rows"]:
        if r["id"] == "tool:go_to" and r["state"] == "unavailable":
            assert r["why"] == skillview.NAV_OFF_WHY
    c.settings["nav"] = "on"
    v = skillview.view(c, "mateo", "social")
    assert "go_to" in v["catalog"]["tool"]
    assert not [r for r in v["effective"]["rows"] if r["id"] == "tool:go_to" and r["state"] == "unavailable"]


def test_effective_takes_the_catalogs_own_reason():
    eff = S.effective(["gesture:*"], ["gesture:*"], {"gesture": ["wave"]}, {"gesture:rest": "no start pose saved"})
    assert eff["unavailable"] == []  # (rest is in no list here: nothing to explain)
    eff = S.effective(["gesture:rest"], ["gesture:rest"], {"gesture": ["wave"]}, {"gesture:rest": "no start pose saved"})
    assert eff["unavailable"] == [{"id": "gesture:rest", "why": "no start pose saved"}]
    eff = S.effective(["gesture:bow"], ["gesture:bow"], {"gesture": ["wave"]})
    assert eff["unavailable"][0]["why"] == S.UNAVAILABLE["gesture"]
