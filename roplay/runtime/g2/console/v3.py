"""Console v3's data (additive to the console: v2 at / is untouched). The Thor SENDS DATA ONLY; the laptop's
browser draws everything (three.js / WebGL: unprojection, colouring, masks, labels, the twin, the ghost).

    GET /v3                         the v3 page (static/v3.html; console_app: npm run build:v3)
    GET /next                       the merged console ("next": v3's world + v2's conversation, setup, system, ramp,
                                    navigation, replay; static/next.html; console_app: npm run build:next). It uses
                                    the same routes as v2 and v3; / stays v2 until the switch (docs/research/console_next_1208)
    GET /v3/rig                     once per page: the cameras' intrinsics, lens, mounts (link + pose) and the
                                    depth reading's corrections, the floor frame, and the rates the page asks for
    GET /v3/look/<stamp>            one eyes look as data: the scene the eyes fitted (items, bin, table,
                                    obstacles, pose_std), the view (colour camera pose, intrinsics, lens, the
                                    depth correction), the objects (pose, extents, 2-D box), the mask legend
                                    (label k -> oid), what was asked / chosen, the stage times
    GET /v3/look/<stamp>/color.jpg  the head colour JPEG as the eyes saved it (no re-encode)
    GET /v3/look/<stamp>/depth.rz   the look's depth, RZ16 (v3enc.py: lossless, zlib; ~3x smaller)
    GET /v3/look/<stamp>/labels.rz  every mask in one 8-bit label image, RL8 (~5 KB)
    GET /v3/look/<stamp>/left.jpg, right.jpg   the wrist frames of the look's capture, when saved
    WS  /v3/ws                      {"sub": ["world"]}: the world's file-based state pushed when it changes --
                                    the newest look, a look in flight, the newest pick record (the twin scene the
                                    rehearsal used, its grips tried / chosen, the rehearsal and the real run), the
                                    live session's safety so far. {"sub": []} (or a hidden tab) stops it.
    GET /v3/stats                   what v3 cost here so far: per producer, calls, bytes, seconds

Live robot data stays on /feed (feedlink.py): joints, head colour, LiDAR, and the head depth -- for a v3 page
compressed to RZ16 (`zdepth` in its want) in a worker thread of this process, never in the feed or the voice loop.

No viewer = no work: the world watcher runs only while a page subscribes to it, a look's files are encoded only
when asked for (then kept: a look never changes), and depth is compressed only while a page wants it.
Rates are set here, not on the page (no Low / Std / High): $ROPLAY_V3_* below.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple

from aiohttp import WSMsgType, web

log = logging.getLogger("roplay.console")
HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PROFILE = os.path.join(ROOT, "configs", "robots", "agibot_g2_omnipicker.yaml")
HEAD_CALIB = os.path.join(ROOT, "configs", "robots", "agibot_g2_omnipicker_head_calib.json")
FLOOR_TO_BASE_LINK = 0.040822  # base_link's height over the floor in the twin (g2.xml), as robot3d.ts
STAMP = re.compile(r"^\d{8}_\d{6}$")


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# One fixed rate per stream (server-side; the page has no quality control). Each costs the Thor only while a
# v3 view that shows it is open.
RATES = {
    "q_hz": _env("ROPLAY_V3_Q_HZ", 30),          # joint states for the live robot (~0.3 KB a message)
    "depth_hz": _env("ROPLAY_V3_DEPTH_HZ", 5),   # head depth 320x200 while the 3D world shows live depth
    "head_hz": _env("ROPLAY_V3_HEAD_HZ", 10),    # head colour (the camera strip; also colours the cloud)
    "wrist_hz": _env("ROPLAY_V3_WRIST_HZ", 2),   # each wrist while the strip is open (~400 KB a JPEG: 2 Hz = 0.8 MB/s each)
    "lidar_hz": _env("ROPLAY_V3_LIDAR_HZ", 5),   # chassis LiDARs while the LiDAR layer is on
    "lidar_stride": int(_env("ROPLAY_V3_LIDAR_STRIDE", 2)),
    "world_s": _env("ROPLAY_V3_WORLD_S", 1.0),   # how often the world's files are checked while subscribed
}
LOOK_CACHE = int(_env("ROPLAY_V3_LOOK_CACHE", 12))  # encoded look files kept in memory (a look never changes)


# ---- the rig: cameras as the eyes read them (profile + the head calibration) ------------------------------------
def load_rig(profile: str = PROFILE, calib: Optional[str] = None) -> Dict[str, Any]:
    """The cameras for the page: intrinsics (fx fy cx cy), lens (k1 k2 p1 p2 k3), size, mount (the link it sits
    on, t, q xyzw: the camera's pose in that link) and the small pose corrections of the head calibration
    (rotation vector in degrees, mm; optical frame x right, y down, z ahead): the head depth is read on the colour
    camera's grid (registered_to_color) with the colour camera's raw pose, then its own correction, as
    eyes/selfcal.head_cameras does."""
    import yaml

    P = yaml.safe_load(open(profile))
    cams = P.get("cameras") or {}
    try:
        c = json.load(open(calib or os.environ.get("ROPLAY_HEAD_CALIB") or HEAD_CALIB)).get("calib") or {}
    except (OSError, ValueError):
        c = {}

    def cam(name: str) -> Optional[Dict[str, Any]]:
        s = cams.get(name)
        if not s:
            return None
        m = s.get("mount") or {}
        return {"size": s.get("size"), "intrinsics": s.get("intrinsics"), "lens": s.get("distortion"),
                "parent": m.get("parent"), "t": m.get("t"), "q": m.get("q")}

    head = cam("head_color")
    if head:
        head["corr"] = {"t_mm": c.get("color_t_mm") or [0, 0, 0], "r_deg": c.get("color_r_deg") or [0, 0, 0]}
    hd = cams.get("head_depth") or {}
    depth = {"registered": bool(hd.get("registered_to_color", True)) if c.get("depth_registered") is None else bool(c["depth_registered"]),
             "reads_as": "head", "scale_m": float(hd.get("depth_scale_m") or 0.001) * float(c.get("depth_scale") or 1.0),
             "corr": {"t_mm": c.get("depth_t_mm") or [0, 0, 0], "r_deg": c.get("depth_r_deg") or [0, 0, 0]},
             "live_stride": 2}  # feed.py halves the 640x400 image by taking every other pixel
    return {"frame": "base_link (the robot model's); scene / look files: the floor under it, z - floor_to_base_link",
            "floor_to_base_link": FLOOR_TO_BASE_LINK,
            "cams": {"head": head, "depth": depth, "left": cam("left_wrist_color"), "right": cam("right_wrist_color")},
            "rates": dict(RATES), "depth_codec": "rz16", "labels_codec": "rl8"}


# ---- a look's files ---------------------------------------------------------------------------------------------
def look_files(look_dir: str) -> Dict[str, Optional[str]]:
    """Where a look's files are: the eyes' own folder (<stamp>_look: head_color.jpg, head_depth.npy, masks.npz,
    look.json, result.json, pose_tf.json), else the raw capture (raw/look_*). (replay.py's, without its imports.)"""
    sub = sorted(glob.glob(os.path.join(look_dir, "*_look")))
    d = sub[-1] if sub else None
    f = lambda *names: next((p for p in names if p and os.path.isfile(p)), None)  # noqa: E731
    j = lambda n: os.path.join(d, n) if d else None  # noqa: E731
    raw = os.path.join(look_dir, "raw")
    return {"dir": d, "scene": f(os.path.join(look_dir, "scene.yaml")), "marked": f(os.path.join(look_dir, "marked.png")),
            "color": f(j("head_color.jpg"), os.path.join(raw, "look_head_color.jpg")),
            "depth": f(j("head_depth.npy"), os.path.join(raw, "look_head_depth.npy")),
            "masks": f(j("masks.npz")), "look": f(j("look.json")), "result": f(j("result.json"), os.path.join(look_dir, "result.json")),
            "pose": f(j("pose_tf.json"), os.path.join(raw, "look.json")),
            "left": f(os.path.join(raw, "look_left_wrist_color.jpg")), "right": f(os.path.join(raw, "look_right_wrist_color.jpg"))}


def item_memory_for(scene: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The item memory's summary (roplay.storage.item_memory) for each item of a look the eyes matched to a memory:
    {memory id: summary}, for the Plan pane's item cards. None when nothing matched or there is no memory."""
    ids = {it.get("memory_id") for it in (scene or {}).get("items") or [] if isinstance(it, dict) and it.get("memory_id")}
    if not ids:
        return None
    try:
        from roplay.storage.item_memory import ItemMemory

        mem = ItemMemory.default()
    except Exception:  # noqa: BLE001 -- the card just shows less
        return None
    if mem is None:
        return None
    out = {}
    for i in ids:
        rec = mem.get(i)
        if rec is not None:
            s = rec.summary()
            out[i] = {k: s[k] for k in ("id", "name", "mass_kg", "mass_std_kg", "weighed_n", "consistent", "grasps", "held",
                                        "slipped", "missed", "success_rate", "width_m")}
    return out or None


def _read_json(p: Optional[str]) -> Any:
    if not p:
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _mtime(p: str) -> float:
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0.0


# ---- the world: the newest look, the newest pick record (the twin), the live session ------------------------------
def pick_summary(name: str, x: Dict[str, Any], mtime: float) -> Dict[str, Any]:
    """A pick record (pick_place's a1 log, a live session's a4/picks log: the same shape) for the page: the twin
    scene the rehearsal ran in, the look it came from, the grips the planner tried (and why each was dropped), the
    rehearsal's tries and the grip it held with (its pose), its time split, and the real run's outcome."""
    reh = x.get("rehearsal") if isinstance(x.get("rehearsal"), dict) else {}
    real = x.get("real") if isinstance(x.get("real"), dict) else None
    pick = reh.get("pick") if isinstance(reh.get("pick"), dict) else {}
    data = pick.get("data") if isinstance(pick.get("data"), dict) else {}
    grips = [g for g in (reh.get("grips") or []) if isinstance(g, dict)]
    held = next((g for g in grips if g.get("result") == "held"), grips[-1] if grips else None)
    sf = x.get("scene_file") or ""
    m = re.search(r"/eyes/(\d{8}_\d{6})/scene\.yaml$", str(sf))
    here = os.path.dirname(name)
    side = lambda k: f"{here}/{x[k]}" if x.get(k) else None  # noqa: E731
    timing = reh.get("timing") if isinstance(reh.get("timing"), dict) else None
    return {
        "name": name, "mtime": mtime, "t": x.get("t"), "item": x.get("item"), "label": x.get("label"),
        "look": m.group(1) if m else None, "scene": x.get("scene") if isinstance(x.get("scene"), dict) else None,
        "traj": side("traj_file"), "gate": side("gate_file"),
        "rehearsal": {
            "ok": reh.get("ok"), "why": reh.get("why"), "summary": reh.get("summary"),
            "grip": reh.get("grip") or (held or {}).get("grip") or data.get("grip"),
            "held": {k: held.get(k) for k in ("grip", "arm", "result", "gap_m", "item_width_m", "grasp_tcp_base",
                                               "approach_base", "grasp_rel_item")} if held else None,
            "tried": data.get("plan_tried"), "notes": [str(n) for n in (data.get("plan_notes") or [])][:80],
            "tries": [{"grip": t.get("grip"), "ok": t.get("ok"), "why": t.get("why")} for t in (reh.get("tries") or []) if isinstance(t, dict)],
            "timing": {k: timing.get(k) for k in ("plan_s", "rehearse_s", "total_s", "wall_s", "tries")} if timing else None,
            "t_sim_s": reh.get("t_sim_s"), "hits": reh.get("hits") or [],
            "violations": ((reh.get("clearance") or {}).get("violations") or [])[:10] if isinstance(reh.get("clearance"), dict) else [],
        },
        "real": {"ok": real.get("ok"), "verdict": real.get("verdict"), "why": real.get("why"), "stage": real.get("stage"),
                 "drop": {k: (real.get("drop") or {}).get(k) for k in ("ok", "verdict", "why")} if isinstance(real.get("drop"), dict) else None,
                 "safety": {k: (real.get("safety") or {}).get(k) for k in ("ok", "top_speed_rad_s", "speed_cap_rad_s", "tube_max_mrad", "plan_gap_max_mrad", "clipped_ticks")}
                 if isinstance(real.get("safety"), dict) else None} if real else None,
    }


class V3:
    """Console v3's handlers on a console (server.Console, or replay.Replay over a copy of a robot day)."""

    def __init__(self, console):
        self.c = console
        self.subs: Set[Any] = set()          # /v3/ws sockets subscribed to the world
        self.task: Optional[asyncio.Task] = None
        self.world: Optional[Dict[str, Any]] = None
        self.sig: Optional[Tuple] = None
        self.cache: "OrderedDict[Tuple[str, str], Tuple[bytes, Dict[str, Any]]]" = OrderedDict()
        self.stats: Dict[str, Dict[str, float]] = {}
        self.builds = 0  # world snapshots built (the no-viewer = no-work test reads it)
        self._rig: Optional[Dict[str, Any]] = None

    # -- bookkeeping: what each producer cost here
    def _count(self, what: str, nbytes: int, secs: float) -> None:
        s = self.stats.setdefault(what, {"n": 0, "bytes": 0, "s": 0.0})
        s["n"] += 1
        s["bytes"] += int(nbytes)
        s["s"] += float(secs)

    @property
    def data(self) -> str:
        return self.c.data

    def looks_dir(self) -> str:
        return os.path.join(self.data, "eyes")

    def look_dir(self, stamp: str) -> str:
        if not STAMP.match(stamp or ""):
            raise web.HTTPNotFound()
        d = os.path.join(self.looks_dir(), stamp)
        if not os.path.isdir(d):
            raise web.HTTPNotFound()
        return d

    # -- routes
    def install(self, app: web.Application) -> None:
        for path, h in (("/v3", self.page), ("/next", self.next_page), ("/v3/rig", self.rig_h), ("/v3/stats", self.stats_h), ("/v3/ws", self.ws),
                        ("/v3/look/{stamp}", self.look_h), ("/v3/look/{stamp}/{what}", self.look_file)):
            app.router.add_get(path, h)

        async def stop(app):
            if self.task:
                self.task.cancel()
            for ws in list(self.subs):
                await ws.close()

        app.on_shutdown.append(stop)

    async def page(self, request: web.Request) -> web.StreamResponse:
        path = os.path.join(STATIC, "v3.html")
        if not os.path.isfile(path):
            return web.Response(status=404, text="console v3 not built: cd console_app && npm install && npm run build:v3")
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def next_page(self, request: web.Request) -> web.StreamResponse:
        path = os.path.join(STATIC, "next.html")
        if not os.path.isfile(path):
            return web.Response(status=404, text="console next not built: cd console_app && npm install && npm run build:next")
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    def rig(self) -> Dict[str, Any]:
        if self._rig is None:
            self._rig = load_rig()
        return self._rig

    async def rig_h(self, request: web.Request) -> web.StreamResponse:
        try:
            return web.json_response(self.rig(), headers={"Cache-Control": "no-store"})
        except (OSError, ValueError, KeyError) as e:
            return web.Response(status=500, text=f"rig not readable: {e}")

    async def stats_h(self, request: web.Request) -> web.StreamResponse:
        feed = getattr(self.c, "feed", None)
        z = dict(getattr(feed, "z", {}) or {})
        return web.json_response({"producers": self.stats, "zdepth": z, "world_builds": self.builds,
                                  "world_subscribers": len(self.subs), "watcher": bool(self.task and not self.task.done()),
                                  "rates": RATES}, headers={"Cache-Control": "no-store"})

    # -- one look
    def look_meta(self, stamp: str) -> Dict[str, Any]:
        import yaml

        d = self.look_dir(stamp)
        lf = look_files(d)
        out: Dict[str, Any] = {"stamp": stamp, "files": {k: bool(v) for k, v in lf.items() if k not in ("dir", "scene", "look", "result", "pose")}}
        said = self.c._look_said(d) if lf["scene"] else {}
        out.update(phrase=said.get("phrase"), chosen=said.get("chosen"))
        scene = None
        if lf["scene"]:
            try:
                scene = yaml.safe_load(open(lf["scene"]))
            except (OSError, yaml.YAMLError) as e:
                out["error"] = f"scene.yaml: {e}"
        out["scene"] = {k: v for k, v in (scene or {}).items() if k != "views"} or None
        out["memory"] = item_memory_for(out["scene"])
        lk = _read_json(lf["look"]) or {}
        reading = lk.get("reading") if isinstance(lk.get("reading"), dict) else {"registered": True}
        view = next((v for v in (scene or {}).get("views") or [] if v.get("source") == "head"), None)
        rig = self.rig()
        if view:
            out["view"] = {"T": view["T"], "intrinsics": view["intrinsics"], "size": view.get("size") or [640, 400],
                           "lens": (rig["cams"].get("head") or {}).get("lens"),
                           "reading": {k: reading.get(k) for k in ("registered", "depth_t_mm", "depth_r_deg", "color_t_mm", "color_r_deg", "depth_scale")},
                           "frame": "colour camera (optical) -> floor"}
        else:
            out["view"] = None
        out["objects"] = [{k: o.get(k) for k in ("oid", "label", "shape", "pose", "extents", "box2d", "colour", "flat", "held", "score",
                                                 "occluded_by", "n_points")} for o in lk.get("objects") or [] if isinstance(o, dict)]
        out["bin"] = lk.get("bin")
        out["hits"] = lk.get("hits") or []
        if lf["masks"]:
            try:
                out["legend"] = self.labels(stamp, lf)[1]
            except (OSError, ValueError, KeyError) as e:
                out["legend"], out["masks_error"] = [], str(e)
        else:
            out["legend"] = []
        out["times"] = self.c.look_times(d) if lf["scene"] else None
        res = _read_json(lf["result"]) or {}
        out["result"] = {k: res.get(k) for k in ("secs", "segmenter", "vlm", "chosen")} if res else None
        pose = _read_json(lf["pose"]) or {}
        out["joints"] = pose.get("joints")
        out["mtime"] = _mtime(lf["scene"] or d)
        return out

    def _cached(self, key: Tuple[str, str], make) -> Tuple[bytes, Dict[str, Any]]:
        hit = self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit
        t0 = time.perf_counter()
        body, extra = make()
        self._count(key[1], len(body), time.perf_counter() - t0)
        self.cache[key] = (body, extra)
        while len(self.cache) > LOOK_CACHE * 2:
            self.cache.popitem(last=False)
        return body, extra

    def labels(self, stamp: str, lf: Optional[Dict[str, Optional[str]]] = None) -> Tuple[bytes, List[Dict[str, Any]]]:
        from roplay.runtime.g2.console.v3enc import label_image, masks_from_npz, rl8

        lf = lf or look_files(self.look_dir(stamp))

        def make():
            if not lf["masks"]:
                raise KeyError("no masks")
            lab, legend = label_image(masks_from_npz(lf["masks"]))
            return rl8(lab), {"legend": legend}
        body, extra = self._cached((stamp, "labels.rz"), make)
        return body, extra["legend"]

    def depth(self, stamp: str) -> bytes:
        import numpy as np

        from roplay.runtime.g2.console.v3enc import rz16

        lf = look_files(self.look_dir(stamp))

        def make():
            if not lf["depth"]:
                raise KeyError("no depth")
            d = np.load(lf["depth"])
            d = np.where(d >= 65535, 0, d).astype("<u2")
            return rz16(d, 1), {}
        return self._cached((stamp, "depth.rz"), make)[0]

    async def look_h(self, request: web.Request) -> web.StreamResponse:
        t0 = time.perf_counter()
        out = await asyncio.get_running_loop().run_in_executor(None, self.look_meta, request.match_info["stamp"])
        body = json.dumps(out, separators=(",", ":"))
        self._count("look.json", len(body), time.perf_counter() - t0)
        return web.Response(text=body, content_type="application/json", headers={"Cache-Control": "no-store"})

    async def look_file(self, request: web.Request) -> web.StreamResponse:
        stamp, what = request.match_info["stamp"], request.match_info["what"]
        d = self.look_dir(stamp)
        lf = look_files(d)
        as_is = {"color.jpg": "color", "left.jpg": "left", "right.jpg": "right", "marked.png": "marked"}
        if what in as_is:  # files as the eyes saved them: no decoding, no re-encoding
            p = lf[as_is[what]]
            if not p:
                raise web.HTTPNotFound()
            self._count(what, os.path.getsize(p), 0.0)
            return web.FileResponse(p, headers={"Cache-Control": "max-age=86400"})
        loop = asyncio.get_running_loop()
        try:
            if what == "depth.rz":
                body = await loop.run_in_executor(None, self.depth, stamp)
            elif what == "labels.rz":
                body = (await loop.run_in_executor(None, self.labels, stamp, lf))[0]
            else:
                raise web.HTTPNotFound()
        except (KeyError, OSError, ValueError):
            raise web.HTTPNotFound()
        return web.Response(body=body, content_type="application/octet-stream", headers={"Cache-Control": "max-age=86400"})

    # -- the world, pushed to subscribers
    def _newest(self, d: str, pat: re.Pattern) -> Tuple[Optional[str], float]:
        try:
            names = [n for n in os.listdir(d) if pat.match(n)]
        except OSError:
            return None, 0.0
        if not names:
            return None, 0.0
        best = max(names, key=lambda n: (_mtime(os.path.join(d, n)), n))
        return best, _mtime(os.path.join(d, best))

    PICK = re.compile(r"^\d{8}_\d{6}_[\w.-]+(?<!\.traj)(?<!\.gate)\.json$")
    SESSION = re.compile(r"^\d{8}_\d{6}_live_[\w-]+\.json$")

    def signature(self) -> Tuple:
        """What changes when the world does: a few stats and directory listings (no file is read)."""
        eyes = self.looks_dir()
        looks = [n for n in (os.listdir(eyes) if os.path.isdir(eyes) else []) if STAMP.match(n)]
        newest = max(looks) if looks else None
        picks = [self._newest(os.path.join(self.data, k), self.PICK) for k in ("a4/picks", "a1")]
        sess = self._newest(os.path.join(self.data, "a4"), self.SESSION)
        return (newest, _mtime(os.path.join(eyes, newest, "scene.yaml")) if newest else 0.0,
                _mtime(os.path.join(eyes, "looking.json")), tuple(picks), sess)

    def build_world(self) -> Dict[str, Any]:
        self.builds += 1
        eyes = self.looks_dir()
        looks = sorted((n for n in (os.listdir(eyes) if os.path.isdir(eyes) else []) if STAMP.match(n)
                        and os.path.isfile(os.path.join(eyes, n, "scene.yaml"))), reverse=True)
        look = None
        if looks:
            p = os.path.join(eyes, looks[0])
            said = self.c._look_said(p)
            look = {"stamp": looks[0], "mtime": _mtime(os.path.join(p, "scene.yaml")), "phrase": said.get("phrase"),
                    "chosen": said.get("chosen"), "times": self.c.look_times(p)}
        looking = _read_json(os.path.join(eyes, "looking.json"))
        if not isinstance(looking, dict) or time.time() - float(looking.get("since") or 0) > 300:
            looking = None
        best = None
        for k in ("a4/picks", "a1"):
            n, mt = self._newest(os.path.join(self.data, k), self.PICK)
            if n and (best is None or mt > best[2]):
                best = (k, n, mt)
        pick = None
        if best:
            x = _read_json(os.path.join(self.data, best[0], best[1]))
            if isinstance(x, dict) and ("rehearsal" in x or "scene" in x):
                pick = pick_summary(f"{best[0]}/{best[1]}", x, best[2])
        sess = None
        n, mt = self._newest(os.path.join(self.data, "a4"), self.SESSION)
        if n:
            x = _read_json(os.path.join(self.data, "a4", n)) or {}
            s = x.get("safety_now") if isinstance(x.get("safety_now"), dict) else ((x.get("out") or {}).get("safety") if isinstance(x.get("out"), dict) else None)
            sess = {"name": f"a4/{n}", "mtime": mt, "live": bool(x.get("live")), "real": bool(x.get("real")), "closed": x.get("closed"),
                    "rehearsals": [{"item": r.get("item"), "ok": r.get("ok")} for r in x.get("rehearsals") or [] if isinstance(r, dict)][-20:],
                    "safety": {k: s.get(k) for k in ("commands_checked", "top_speed_rad_s", "speed_cap_rad_s", "clipped_ticks", "tube_max_mrad",
                                                     "plan_gap_max_mrad", "ticks", "ticks_near_watchdog", "tick_late_max_ms")} if isinstance(s, dict) else None,
                    "violations": len((s or {}).get("violations") or []) if isinstance(s, dict) else 0}
        return {"t": "world", "at": time.time(), "look": look, "looking": looking, "pick": pick, "session": sess}

    async def watch(self) -> None:
        """While anyone subscribes: check the world's files every RATES['world_s'], push a snapshot on a change."""
        loop = asyncio.get_running_loop()
        try:
            while self.subs:
                t0 = time.perf_counter()
                sig = await loop.run_in_executor(None, self.signature)
                if sig != self.sig or self.world is None:
                    self.world = await loop.run_in_executor(None, self.build_world)
                    self.sig = sig
                    body = json.dumps(self.world, separators=(",", ":"), default=str)
                    for ws in list(self.subs):
                        try:
                            await ws.send_str(body)
                        except Exception:  # noqa: BLE001 -- a page that went away
                            self.subs.discard(ws)
                    self._count("world", len(body) * max(1, len(self.subs)), time.perf_counter() - t0)
                else:
                    self._count("world_check", 0, time.perf_counter() - t0)
                await asyncio.sleep(RATES["world_s"])
        finally:
            self.task = None

    async def ws(self, request: web.Request) -> web.StreamResponse:
        from roplay.runtime.g2.console.server import origin_ok

        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not connect")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1 << 14)
        await ws.prepare(request)
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(m, dict) or not isinstance(m.get("sub"), list):
                    continue
                if "world" in m["sub"]:
                    new = ws not in self.subs
                    self.subs.add(ws)
                    if self.task is None or self.task.done():
                        self.sig = None  # (re)started: the first check rebuilds and sends to everyone subscribed
                        self.task = asyncio.create_task(self.watch())
                    elif new and self.world is not None:
                        await ws.send_str(json.dumps(self.world, separators=(",", ":"), default=str))
                else:
                    self.subs.discard(ws)
        finally:
            self.subs.discard(ws)
        return ws


def install(app: web.Application, console) -> V3:
    v = V3(console)
    v.install(app)
    app["v3"] = v
    return v
