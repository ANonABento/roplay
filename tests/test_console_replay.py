"""Console replay (server.py --replay, replay.py): a saved robot day browsed with no robot. Synthetic data
in the robot's layout; the paths inside the logs name /data/roplay and are mapped to the copy."""

import asyncio
import json

import numpy as np
import pytest


@pytest.fixture
def day(tmp_path):
    import yaml

    eyes = tmp_path / "eyes" / "20261205_124507"
    look = eyes / "20261205_124558_149_look"
    look.mkdir(parents=True)
    (eyes / "raw").mkdir()
    # a head camera 1 m above the floor at x=0, looking straight down (optical z = -z, x = -y, y = -x)
    T = [[0, -1, 0, 0.6], [-1, 0, 0, 0.0], [0, 0, -1, 1.766], [0, 0, 0, 1]]
    scene = {"table": {"near_x": 0.4, "height": 0.766, "depth": 0.4, "length": 1.0, "y": 0.0},
             "bin": {"x": 0.9, "y": 0.0, "size": [0.3, 0.2, 0.1], "z": 0.766, "yaw": 0.0},
             "items": [{"name": "obj_3", "shape": "box", "dims": [0.1, 0.1, 0.1], "x": 0.6, "y": 0.0, "yaw": 0.0}],
             "obstacles": [{"name": "seen_0", "x": 0.6, "y": 0.5, "z": 0.2, "size": [0.1, 0.1, 0.1]}],
             "views": [{"T": T, "intrinsics": [300.0, 300.0, 320.0, 200.0], "size": [640, 400], "source": "head"}]}
    (eyes / "scene.yaml").write_text("# eyes_scene.py 20261205_124507: 'the white cube' -> obj_3. Robot frame.\n" + yaml.safe_dump(scene))
    (eyes / "raw" / "look.json").write_text(json.dumps({"t": 1796445907.0, "joints": {"j": 0.0}}))  # 12:45:07 at UTC+8
    m = np.zeros((400, 640), bool)
    m[150:250, 270:370] = True
    np.savez(look / "masks.npz", obj_3=np.packbits(m.ravel()), _shape=np.array([400, 640]))
    np.save(look / "head_depth.npy", np.full((400, 640), 1000, np.uint16))
    (look / "look.json").write_text(json.dumps({"reading": {"registered": True}, "surfaces": [], "regions": []}))
    a1 = tmp_path / "a1"
    a1.mkdir()
    (a1 / "20261205_125019_obj_3.json").write_text(json.dumps({
        "item": "obj_3", "t": "2026-12-05 12:45:59", "scene_file": "/data/roplay/eyes/20261205_124507/scene.yaml",
        "rehearsal": {"ok": True, "why": "done"}, "real": {"ok": True, "verdict": "done (unchecked)"},
        "traj_file": "20261205_125019_obj_3.traj.json"}))
    (a1 / "20261205_125019_obj_3.traj.json").write_text("{}")
    a4 = tmp_path / "a4"
    a4.mkdir()
    (a4 / "20261205_170947_live_real.json").write_text(json.dumps({
        "t": "2026-12-05 17:09:47", "wall_s": 359.5, "real": True, "live": True, "turns": [{"heard": "the cube please", "steps": []}],
        "out": {"looks": [{"scene": "/data/roplay/eyes/20261205_124507/scene.yaml"}]}}))
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "20261205_170936_rookie.log").write_text("arm log /data/roplay/a4/20261205_170947_live_real.json\n")
    (tmp_path / "a3").mkdir()
    (tmp_path / "a3" / "grips.jsonl").write_text(json.dumps({"t": "2026-12-05 17:13:54", "item": "obj_3", "result": "held"}) + "\n")
    snap = tmp_path / "snap_1205"
    snap.mkdir()
    fields = [["x", 0, 7, 1], ["y", 4, 7, 1], ["z", 8, 7, 1]]
    (snap / "lidar_meta.json").write_text(json.dumps({"front": {"point_step": 12, "fields": fields}}))
    (snap / "sensor_extrinsics.json").write_text(json.dumps({"kChassisFrontLidarToBaseLink": {"t": [0.1, 0.2, 0.3], "q_xyzw": [0, 0, 0.7071068, 0.7071068]}}))
    np.savez(snap / "lidar_static.npz", front_0=np.array([[1, 0, 0], [0, 0, 0], [np.nan, 0, 0]], "<f4").view(np.uint8).ravel())
    (snap / "pose_tf.json").write_text(json.dumps({"t": 1796462181.0, "joints": {}}))
    return tmp_path


def test_index_links_runs_looks_logs_and_grips(day):
    from roplay.runtime.g2.console.replay import build_index

    ix = build_index(str(day))
    by = {e["kind"]: e for e in ix["entries"]}
    assert by["pick"]["look"] == "20261205_124507" and by["pick"]["traj"] == "a1/20261205_125019_obj_3.traj.json"
    v = by["voice"]
    assert v["stamp"] == "20261205_170947" and v["end"] == "20261205_171547"  # start + wall time
    assert v["logs"] == ["sessions/20261205_170936_rookie.log"] and [g["result"] for g in v["grips"]] == ["held"]
    assert "log" not in by  # the session log belongs to the session
    assert ix["snaps"][0]["when"] == "2026-12-05 17:16:21"  # the robot's clock (from the eyes' raw capture)


def test_look_projects_the_scene_where_the_mask_is(day):
    from roplay.runtime.g2.console.replay import Replay, depth_cloud

    r = Replay(str(day))
    d = r.look_detail("20261205_124507")
    assert d["chosen"] == "obj_3" and d["masks"][0]["name"] == "obj_3"
    item = next(o for o in d["overlay"] if o["name"] == "obj_3")
    uv = np.concatenate([np.array(line) for line in item["lines"]])
    # the box's footprint (0.55-0.65, -0.05-0.05) seen from 0.9-1.0 m: around the image centre, like its mask
    assert 255 < uv[:, 0].min() < uv[:, 0].max() < 385 and 135 < uv[:, 1].min() < uv[:, 1].max() < 265
    pts = depth_cloud(np.full((400, 640), 1000, np.uint16), np.array(d["view"]["T"], float), d["view"]["intrinsics"], None, {"registered": True}, stride=40)
    assert np.allclose(pts[:, 2], 0.766, atol=1e-6)  # 1 m below the camera: the table top
    # the a1 run made from this look is found through the mapped /data/roplay path
    from aiohttp.test_utils import make_mocked_request

    lk = json.loads(asyncio.run(r.look(make_mocked_request("GET", "/looks/x", match_info={"stamp": "20261205_124507"}))).body)
    assert [x["name"] for x in lk["runs"]] == ["a1/20261205_125019_obj_3.json"]


def test_lidar_into_base_link(day):
    from roplay.runtime.g2.console.replay import lidar_points

    pts, note = lidar_points(str(day / "snap_1205"))
    # (1, 0, 0) turned 90 deg about z, then moved: (0.1, 1.2, 0.3); the zero and NaN points dropped
    assert note["frame"] == "base_link" and pts.shape == (1, 3)
    assert np.allclose(pts[0], [0.1, 1.2, 0.3], atol=1e-5)


def test_replay_socket_refuses_every_command(day):
    from aiohttp.test_utils import TestClient, TestServer
    from roplay.runtime.g2.console.replay import make_replay_app

    async def go():
        async with TestClient(TestServer(make_replay_app(str(day)))) as c:
            ws = await c.ws_connect("/ws")
            hello = json.loads((await ws.receive()).data)
            assert hello["t"] == "hello" and hello["replay"] == str(day) and hello["state"][0] == "stop"
            await ws.send_str(json.dumps({"cmd": "start"}))
            seen = [json.loads((await ws.receive()).data) for _ in range(4)]
            assert any(m.get("t") == "log" and "refused" in m["line"]["text"] for m in seen)
            r = await c.get("/replay/log/sessions/..%2Fa3%2Fgrips.jsonl")
            assert r.status == 404
            r = await c.get("/replay/look/20261205_124507/masks.png")
            assert r.status == 200 and (await r.read())[:4] == b"\x89PNG"
            await ws.close()

    asyncio.run(go())
