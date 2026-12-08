"""A live session's real picks in the console's plan view: table_live writes a4/picks/<time>_<item>.json (pick_place's
shape) with its rehearsal's .traj.json / .gate.json beside it (RehearsedSkills.on_rehearsed / on_real), and
/looks/{stamp} lists them under the look they were made from, so 3D Sim -> Plan view replays the ghost for the real
demo too (it listed a1 only)."""

import asyncio
import json
import types

import pytest

pytest.importorskip("aiohttp")


class Meas:
    def __init__(self, d):
        self.d = d

    def model_dump(self):
        return self.d


def test_live_picks_write_the_plan_view_sidecars_and_the_look_lists_them(tmp_path, monkeypatch):
    from aiohttp.test_utils import make_mocked_request

    from roplay.runtime.g2.console.server import make_app
    from roplay.voice import table_live
    from roplay.voice.table_live import TableLive

    data = tmp_path / "data"
    eyes = data / "eyes" / "20261208_101500"
    eyes.mkdir(parents=True)
    (eyes / "scene.yaml").write_text("# eyes_scene.py 20261208_101500: 'the can' -> obj_2. Robot frame, metres.\nitems: []\n")
    monkeypatch.setattr(table_live, "DATA", data)
    sess = types.SimpleNamespace(labels={"obj_2": "can"}, _log_path=None, scene_path=str(eyes / "scene.yaml"),
                                 _write_pick=TableLive._write_pick)
    traj = {"hz": 25, "names": ["j1"], "t": [0.0, 0.04], "q": [[0.0], [0.1]], "stages": [[0.0, "pick:reach:obj_2"]]}
    out = {"ok": True, "traj": traj, "keepout": {"lo": [0, 0, 0], "res": 0.05, "shape": [1, 1, 1], "boxes": []},
           "clearance": {"violations": []}}
    rec = {"item": "obj_2", "ok": True, "why": "done", "hits": [], "grip": "r:side50",
           "timing": {"plan_s": 2.0, "rehearse_s": 6.0, "total_s": 8.0, "tries": 1}}
    scene = {"items": [], "obstacles": [{"name": "seen_0", "x": 0.6, "y": 0.5, "z": 0.2, "size": [0.1, 0.1, 0.1]}]}
    TableLive.pick_rehearsed(sess, "obj_2", out, rec, Meas(scene))
    picks = sorted(p.name for p in (data / "a4" / "picks").iterdir())
    assert len(picks) == 3 and any(p.endswith(".traj.json") for p in picks) and any(p.endswith(".gate.json") for p in picks)
    TableLive.pick_real(sess, "pick", "obj_2", types.SimpleNamespace(ok=True, status="done", say="Holding obj_2.", stage=None))
    TableLive.pick_real(sess, "discard", "obj_2", types.SimpleNamespace(ok=True, status="done", say="In the bin.", stage=None))
    TableLive.pick_real(sess, "pick", "obj_9", types.SimpleNamespace(ok=False, status="failed", say="x", stage="close"))  # not this pick
    log = json.loads(next((data / "a4" / "picks").glob("*_obj_2.json")).read_text())
    assert log["real"]["ok"] is True and log["real"]["drop"]["why"] == "In the bin." and log["label"] == "can"
    assert "keepout" not in log["rehearsal"]  # (moved into the .gate.json)
    gate = json.loads((data / "a4" / "picks" / log["gate_file"]).read_text())
    assert gate["obstacles"][0]["name"] == "seen_0" and gate["keepout"]["res"] == 0.05

    app = make_app(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(data))
    c = app["console"]
    lk = json.loads(asyncio.run(c.look(make_mocked_request("GET", "/looks/x", match_info={"stamp": "20261208_101500"}))).body)
    (run,) = lk["runs"]
    assert run["name"] == f"a4/picks/{log['log_file']}" and run["traj"] == f"a4/picks/{log['traj_file']}"
    assert run["gate"] == f"a4/picks/{log['gate_file']}" and run["real"] is True and run["real_ok"] is True
    assert run["rehearsal_ok"] is True and run["timing"]["total_s"] == 8.0
    # the sidecars are served where the run names them; the session's own log (a4 top level) is not a pick
    r = asyncio.run(c.run_file(make_mocked_request("GET", "/runs/a4/x", match_info={"dir": "a4", "name": run["traj"][3:]})))
    assert r.status == 200
    rows = json.loads(asyncio.run(c.runs(make_mocked_request("GET", "/runs?dir=a4"))).body)
    assert [x["name"] for x in rows] == [run["name"]] and rows[0]["traj"] == run["traj"]
