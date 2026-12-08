"""Console v3 (additive): the compact encodings (v3enc.py), the /v3 endpoints (v3.py), the world subscription
(no viewer = no work), and the compressed live depth on /feed (feedlink.py, only for a page that wants it)."""

import asyncio
import base64
import json
import os
import struct

import numpy as np
import pytest

from roplay.runtime.g2.console import v3enc

aiohttp = pytest.importorskip("aiohttp")
STAMP = "20261208_101600"
FIXTURES = os.path.join(os.path.dirname(__file__), "..", "console_app", "src", "v3", "fixtures.json")


# ---- encodings ----------------------------------------------------------------------------------------------------
def test_rz16_roundtrip_and_smaller():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:200, 0:320]
    d = (800 + 2 * y + (x // 7) + rng.integers(-3, 4, (200, 320))).astype("<u2")
    d[50:60, 100:140] = 0  # holes stay 0
    for planes in (True, False):
        b = v3enc.rz16(d, planes=planes)
        assert b[:4] == b"RZ16" and struct.unpack_from("<HH", b, 6) == (320, 200)
        assert np.array_equal(v3enc.unrz16(b), d)
    assert len(v3enc.rz16(d)) < d.nbytes / 2  # planes + zlib on depth-like data
    with pytest.raises(ValueError):
        v3enc.unrz16(b"XXXX" + b"\0" * 20)


def test_label_image_small_on_top_and_rl8():
    big = np.zeros((40, 60), bool)
    big[5:35, 5:55] = True  # the bin
    small = np.zeros((40, 60), bool)
    small[10:15, 10:15] = True  # an item in it
    lab, legend = v3enc.label_image({"obj_10": big, "obj_2": small})
    assert [e["oid"] for e in legend] == ["obj_2", "obj_10"]  # by number, not as strings
    i_small, i_big = legend[0]["i"], legend[1]["i"]
    assert lab[12, 12] == i_small and lab[30, 30] == i_big and lab[0, 0] == 0
    assert legend[0]["px"] == 25
    b = v3enc.rl8(lab)
    assert b[:4] == b"RL8\0" and np.array_equal(v3enc.unrl8(b), lab)
    assert v3enc.label_image({}) [1] == []


def test_fixtures_match_the_page_decoder():
    """console_app/src/v3/fixtures.json is what decode.test.ts decodes: it must be what these encoders write."""
    fx = json.load(open(FIXTURES))
    d = np.array(fx["depth"]["values"], dtype="<u2").reshape(fx["depth"]["h"], fx["depth"]["w"])
    assert np.array_equal(v3enc.unrz16(base64.b64decode(fx["depth"]["rz16"])), d)
    lab = np.array(fx["labels"]["values"], dtype=np.uint8).reshape(fx["labels"]["h"], fx["labels"]["w"])
    assert np.array_equal(v3enc.unrl8(base64.b64decode(fx["labels"]["rl8"])), lab)


# ---- the rig ----------------------------------------------------------------------------------------------------
def test_rig_from_the_profile():
    from roplay.runtime.g2.console.v3 import load_rig

    r = load_rig()
    h = r["cams"]["head"]
    assert h["parent"] == "head_link3" and len(h["intrinsics"]) == 4 and len(h["q"]) == 4 and len(h["lens"]) == 5
    assert r["cams"]["depth"]["registered"] is True and r["cams"]["depth"]["live_stride"] == 2
    assert r["cams"]["left"]["parent"] == "arm_l_end_link"
    assert r["rates"]["depth_hz"] > 0 and r["floor_to_base_link"] == pytest.approx(0.0408, abs=1e-3)
    assert set(r["cams"]["depth"]["corr"]) == {"t_mm", "r_deg"}


# ---- a look and the endpoints ------------------------------------------------------------------------------------
def write_look(data, stamp=STAMP):
    import yaml
    from PIL import Image

    d = data / "eyes" / stamp
    lk = d / f"{stamp}_123_look"
    lk.mkdir(parents=True)
    depth = (900 + np.arange(400 * 640).reshape(400, 640) % 300).astype("<u2")
    np.save(lk / "head_depth.npy", depth)
    m1 = np.zeros((400, 640), bool)
    m1[100:200, 100:300] = True
    m2 = np.zeros((400, 640), bool)
    m2[150:160, 150:160] = True
    np.savez_compressed(lk / "masks.npz", obj_0=np.packbits(m1), obj_3=np.packbits(m2), _shape=np.array([400, 640]))
    Image.fromarray(np.zeros((400, 640, 3), np.uint8)).save(lk / "head_color.jpg")
    (lk / "look.json").write_text(json.dumps({"reading": {"registered": True, "depth_r_deg": [-0.263, 0, 0.795]},
                                              "objects": [{"oid": "obj_3", "label": None, "shape": "box", "pose": [0.6, -0.1, 0.8, 0.0],
                                                           "extents": [0.07, 0.07, 0.07], "box2d": [150, 150, 159, 159]}],
                                              "bin": "obj_0", "hits": [{"oid": "obj_3", "score": 0.9}],
                                              "timings": {"scene_cloud": 0.2, "objects_encode": 0.8}}))
    (lk / "pose_tf.json").write_text(json.dumps({"joints": {"idx13_head_joint3": 0.35}}))
    scene = {"table": {"near_x": 0.4, "height": 0.77, "depth": 0.7, "length": 1.6, "y": 0.0},
             "items": [{"name": "obj_3", "shape": "box", "dims": [0.07, 0.07, 0.07], "x": 0.6, "y": -0.1, "pose_std": [0.0145, 0.08]}],
             "views": [{"source": "head", "T": np.eye(4).tolist(), "intrinsics": [305.5, 305.44, 319.6, 200.6], "size": [640, 400]}]}
    (d / "scene.yaml").write_text(f"# eyes_scene.py {stamp}: 'the white cube' -> obj_3. Robot frame, metres.\n" + yaml.safe_dump(scene))
    return depth, m1, m2


def write_pick(data, stamp=STAMP, real=True):
    p = data / "a4" / "picks"
    p.mkdir(parents=True, exist_ok=True)
    log = {"t": "2026-12-08 10:16:50", "item": "obj_3", "scene_file": str(data / "eyes" / stamp / "scene.yaml"),
           "scene": {"items": [{"name": "obj_3", "shape": "box", "dims": [0.07, 0.07, 0.07], "x": 0.6, "y": -0.1}]},
           "rehearsal": {"ok": True, "why": "done", "pick": {"data": {"plan_tried": 3, "plan_notes": ["r:side0@f3^7: no opening clears it"]}},
                         "grips": [{"grip": "r:topa", "result": "held", "grasp_tcp_base": [0.6, -0.1, 0.8], "approach_base": [0, 0, -1]}],
                         "tries": [{"grip": "r:topa~", "ok": False, "why": "too close"}]},
           "real": {"ok": True, "verdict": "done", "why": "Holding obj_3."} if real else None,
           "traj_file": "20261208_101650_obj_3.traj.json"}
    (p / "20261208_101650_obj_3.json").write_text(json.dumps(log))
    return log


@pytest.fixture
def app(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console.server import make_app

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path / "gate"))
    (tmp_path / "gate").mkdir()
    data = tmp_path / "data"
    data.mkdir()
    return make_app(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(data)), data


def run(coro):
    return asyncio.run(coro)


def test_v3_look_endpoints(app):
    from aiohttp.test_utils import TestClient, TestServer

    a, data = app
    depth, m1, m2 = write_look(data)

    async def go():
        async with TestClient(TestServer(a)) as cl:
            r = await cl.get(f"/v3/look/{STAMP}")
            assert r.status == 200
            meta = await r.json()
            assert meta["phrase"] == "the white cube" and meta["chosen"] == "obj_3"
            assert meta["view"]["intrinsics"][0] == 305.5 and meta["view"]["reading"]["depth_r_deg"][2] == 0.795
            assert meta["scene"]["items"][0]["pose_std"] == [0.0145, 0.08] and "views" not in meta["scene"]
            assert [e["oid"] for e in meta["legend"]] == ["obj_0", "obj_3"] and meta["objects"][0]["oid"] == "obj_3"
            assert meta["files"]["color"] and meta["files"]["depth"] and meta["files"]["masks"]
            r = await cl.get(f"/v3/look/{STAMP}/depth.rz")
            body = await r.read()
            assert r.status == 200 and np.array_equal(v3enc.unrz16(body), depth) and len(body) < depth.nbytes / 2
            r = await cl.get(f"/v3/look/{STAMP}/labels.rz")
            lab = v3enc.unrl8(await r.read())
            leg = {e["oid"]: e["i"] for e in meta["legend"]}
            assert lab[155, 155] == leg["obj_3"] and lab[120, 120] == leg["obj_0"] and lab[0, 0] == 0
            r = await cl.get(f"/v3/look/{STAMP}/color.jpg")
            assert r.status == 200 and (await r.read())[:2] == b"\xff\xd8"
            assert (await cl.get(f"/v3/look/{STAMP}/left.jpg")).status == 404  # no wrist frames saved
            assert (await cl.get("/v3/look/../etc")).status == 404
            assert (await cl.get("/v3/look/20990101_000000")).status == 404
            assert (await cl.get(f"/v3/look/{STAMP}/x.bin")).status == 404
            r = await cl.get("/v3/rig")
            assert (await r.json())["cams"]["head"]["parent"] == "head_link3"
            st = await (await cl.get("/v3/stats")).json()
            assert st["producers"]["depth.rz"]["n"] == 1 and st["producers"]["labels.rz"]["n"] == 1  # each made once
            await cl.get(f"/v3/look/{STAMP}/depth.rz")
            st = await (await cl.get("/v3/stats")).json()
            assert st["producers"]["depth.rz"]["n"] == 1  # the second time from the cache: a look never changes
            # v2 is untouched: / still serves v2.html (or says it isn't built)
            r = await cl.get("/")
            assert r.status in (200, 404) and ("v2" in (await r.text()) or r.status == 200)
            r = await cl.get("/v3")
            assert r.status in (200, 404)
    run(go())


def test_v3_world_subscription_no_viewer_no_work(app, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    from roplay.runtime.g2.console import v3

    monkeypatch.setitem(v3.RATES, "world_s", 0.05)
    a, data = app
    write_look(data)
    v = a["v3"]

    async def go():
        async with TestClient(TestServer(a)) as cl:
            await asyncio.sleep(0.3)
            assert v.builds == 0 and v.task is None  # nobody subscribed: the files aren't even looked at
            ws = await cl.ws_connect("/v3/ws")
            await ws.send_str(json.dumps({"sub": ["world"]}))
            m = json.loads((await ws.receive(timeout=3)).data)
            assert m["t"] == "world" and m["look"]["stamp"] == STAMP and m["look"]["chosen"] == "obj_3" and m["pick"] is None
            n = v.builds
            await asyncio.sleep(0.3)
            assert v.builds == n  # nothing changed: checked, not rebuilt, nothing sent
            write_pick(data)
            m = json.loads((await ws.receive(timeout=3)).data)
            p = m["pick"]
            assert p["item"] == "obj_3" and p["look"] == STAMP and p["rehearsal"]["ok"] is True
            assert p["rehearsal"]["notes"] == ["r:side0@f3^7: no opening clears it"] and p["rehearsal"]["held"]["grip"] == "r:topa"
            assert p["rehearsal"]["tries"][0]["grip"] == "r:topa~" and p["real"]["ok"] is True and p["traj"] == "a4/picks/20261208_101650_obj_3.traj.json"
            assert p["scene"]["items"][0]["name"] == "obj_3"
            # a second page joins: it gets the world at once
            ws2 = await cl.ws_connect("/v3/ws")
            await ws2.send_str(json.dumps({"sub": ["world"]}))
            m2 = json.loads((await ws2.receive(timeout=3)).data)
            assert m2["pick"]["item"] == "obj_3"
            await ws2.close()
            # unsubscribe (a hidden tab sends this): the watcher stops, no more work
            await ws.send_str(json.dumps({"sub": []}))
            await asyncio.sleep(0.3)
            assert v.task is None and not v.subs
            n = v.builds
            write_pick(data, real=False)
            await asyncio.sleep(0.3)
            assert v.builds == n
            # back (a reload, a tab shown again): the world comes at once, even when nothing changed since
            await ws.send_str(json.dumps({"sub": ["world"]}))
            m = json.loads((await ws.receive(timeout=3)).data)
            assert m["t"] == "world" and m["pick"]["real"] is None
            await ws.send_str(json.dumps({"sub": []}))
            await asyncio.sleep(0.2)
            ws3 = await cl.ws_connect("/v3/ws")
            await ws3.send_str(json.dumps({"sub": ["world"]}))
            assert json.loads((await ws3.receive(timeout=3)).data)["t"] == "world"
            await ws3.close()
            await ws.close()
    run(go())


def test_v3_in_replay(tmp_path):
    """The replay server (a copy of a robot day) serves v3's looks too (read-only)."""
    from aiohttp.test_utils import TestClient, TestServer

    from roplay.runtime.g2.console.replay import make_replay_app

    write_look(tmp_path)

    async def go():
        async with TestClient(TestServer(make_replay_app(str(tmp_path)))) as cl:
            r = await cl.get(f"/v3/look/{STAMP}")
            assert r.status == 200 and (await r.json())["chosen"] == "obj_3"
            r = await cl.get(f"/v3/look/{STAMP}/labels.rz")
            assert r.status == 200
    run(go())


# ---- the live depth on /feed, compressed only for a page that wants it ----------------------------------------------
class _WS:
    def __init__(self):
        self.got = []

        class _T:
            def get_write_buffer_size(s):
                return 0

        class _W:
            transport = _T()
        self._writer = _W()

    async def send_bytes(self, b):
        self.got.append(b)

    async def send_str(self, s):
        self.got.append(s)


def _frame(depth: np.ndarray) -> bytes:
    h, w = depth.shape
    return struct.pack("<BQQHHB", 3, 123, 456, w, h, 1) + depth.astype("<u2").tobytes()


def test_feedlink_zdepth_only_for_a_page_that_wants_it():
    from roplay.runtime.g2.console.feedlink import Client, FeedLink

    async def go():
        f = FeedLink(cmd="true")
        v2, v3c = Client(_WS()), Client(_WS())
        f.clients = {v2, v3c}
        await f.set_want(v2, {"depth": 5})
        await f.set_want(v3c, {"depth": 5, "zdepth": True})
        y, x = np.mgrid[0:200, 0:320]
        d = (700 + y + x // 4).astype("<u2")
        body = _frame(d)

        class R:
            def __init__(self, msgs):
                self.buf = b"".join(struct.pack("<IB", len(m) + 1, 3) + m for m in msgs)

            async def readexactly(self, n):
                if not self.buf:
                    raise asyncio.IncompleteReadError(b"", n)
                out, self.buf = self.buf[:n], self.buf[n:]
                return out
        try:
            await f.read(R([body, body]))
        except asyncio.IncompleteReadError:
            pass
        assert v2.ws.got == [body, body]  # v2 gets the frame as the feed sent it
        (z1, z2) = v3c.ws.got
        cam, ts, rd, w, h, enc = struct.unpack_from("<BQQHHB", z1)
        assert (cam, ts, w, h, enc) == (3, 123, 320, 200, 3) and np.array_equal(v3enc.unrz16(z1[22:]), d)
        assert len(z1) < len(body) / 2 and f.z["frames"] == 2
        assert f.summary()["zdepth"]["frames"] == 2
        # no page wants it compressed: no compression at all
        f.clients = {v2}
        n = f.z["frames"]
        try:
            await f.read(R([body]))
        except asyncio.IncompleteReadError:
            pass
        assert f.z["frames"] == n
    run(go())


def test_item_memory_for_a_look(tmp_path, monkeypatch):
    """The Plan pane's item cards: a look's items the eyes matched to a memory get its summary (mass, grasps)."""
    from roplay.runtime.g2.console.v3 import item_memory_for
    from roplay.storage.item_memory import ItemMemory, signature

    monkeypatch.setenv("ROPLAY_ITEM_MEMORY", str(tmp_path / "memory.jsonl"))
    assert item_memory_for({"items": [{"name": "obj_3"}]}) is None  # nothing matched: nothing to read
    mem = ItemMemory(tmp_path / "memory.jsonl")
    iid = mem.record_pick(["white cube"], signature("box", [0.07, 0.07, 0.07], [0.9, 0.9, 0.9, 1]), grip="r:topa",
                          result="held", payload={"mass_kg": 0.105, "std_kg": 0.012, "ok": True})
    got = item_memory_for({"items": [{"name": "obj_3", "memory_id": iid}, {"name": "obj_4", "memory_id": "gone"}]})
    assert list(got) == [iid] and got[iid]["mass_kg"] == 0.105 and got[iid]["grasps"] == 1
    assert got[iid]["success_rate"] == 1.0
