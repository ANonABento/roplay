"""Replay: the console with no robot, over a copy of a robot's $ROPLAY_DATA (the Mac, after a robot day).

    python -m roplay.runtime.g2.console.server --replay ~/roplay_data/thor_1205/roplay --port 8799
    # open http://127.0.0.1:8799  ->  the Replay screen

Read-only. Nothing here talks to a robot, starts a process or writes a file: the safety socket answers
with a closed gate ("replay: no robot") and refuses every command; the robot-data socket sends nothing.

What it serves besides the console's own /runs and /looks (whose paths it maps: the logs name
/data/roplay/..., the copy lives elsewhere):
- /replay/index: everything saved, one list by time: pick_place runs (a1), voice sessions (a4, with the
  session / voice logs that name them and the grips the robot logged meanwhile), eyes looks, logs not
  tied to a session, and LiDAR snapshots (snap_*/lidar_static.npz).
- /replay/look/<stamp>: one eyes look in full: its scene, what it was asked and chose, the VLM's hits,
  the surfaces and regions, and the scene's table / bin / items / obstacles projected into the head
  colour image (the view's own pose T: colour camera -> floor frame, its intrinsics, the profile's lens).
  Images: color.jpg, depth.png (coloured, 0.3-2.5 m), masks.png (the segmenter's masks, see-through),
  marked.png; cloud.bin: the head depth as points in the floor frame (float32 xyz), read the way the eyes
  read it (registered to colour, the look's own depth correction).
- /replay/lidar/<snap>: both chassis LiDARs' saved sweeps as float32 xyz in base_link (the snapshot's
  sensor_extrinsics kChassis{Front,Back}LidarToBaseLink: pose of the LiDAR in base_link). The scene's floor
  frame is base_link moved down by base_link's height (0.0408 m, the twin's g2.xml).
- /replay/log/<sessions|logs>/<file>: a session's or the voice loop's log, as text.
- /replay/session?name=a4/<file>.json (or a1/...): one recorded session on one clock for the next console's Replay
  (the world + conversation + plan views and a time scrubber): its start and end (epoch s, the copy's stamps read as
  local time, as the log lines' times are), the voice loop's log lines in that window (parsed as the live console
  parses them: voicelog.parse), the looks (the one before it started and those inside) and the pick records inside.
- /replay/world?name=...&at=<epoch s>: console v3's world message as it stood at that time of the session: the newest
  look by then, the newest pick record by then (inside the session), the session's safety so far.
- /ramp: the robot day's ramp checklist from the copy's logs (ramp.py); its notes are read-only here
  (POST /ramp/note answers 403).

Frames: "floor" = on the floor under base_link, +x ahead, +y left, +z up (scene.yaml, gate.json, the
trajectories' item poses, cloud.bin). "base_link" = the robot's base (LiDAR). The page draws both in
base_link (robot3d.ts: the floor-frame groups sit FLOOR_TO_BASE_LINK below it)."""

from __future__ import annotations

import asyncio
import datetime
import glob
import io
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from aiohttp import WSMsgType, web

from roplay.runtime.g2.console.ramp import Ramp
from roplay.runtime.g2.console.server import ROOT, Console, model_name, origin_ok

log = logging.getLogger("roplay.console")
SRC_ROOT = "/data/roplay"  # where the robot wrote the copy's files (the paths inside its logs)
STAMP = re.compile(r"(\d{8})_(\d{6})")
FILE = re.compile(r"^[\w.-]+$")
LOG_DIRS = ("sessions", "logs")
PROFILE = os.path.join(ROOT, "configs", "robots", "agibot_g2_omnipicker.yaml")
REPLAY_GATE = ["stop", "replay: no robot (a saved run is being looked at)"]


def stamp_of(name: str) -> Optional[str]:
    m = STAMP.search(name or "")
    return f"{m.group(1)}_{m.group(2)}" if m else None


def stamp_text(stamp: Optional[str]) -> str:
    """20261205_124507 -> 2026-12-05 12:45:07 (the robot's local clock)."""
    if not stamp:
        return ""
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"


def text_stamp(t: Any) -> Optional[str]:
    """"2026-12-05 12:45:59" -> 20261205_124559."""
    m = re.match(r"^(\d{4})-(\d\d)-(\d\d)[ T](\d\d):(\d\d):(\d\d)", str(t or ""))
    return "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:]) if m else None


def shift_stamp(stamp: str, secs: float) -> str:
    d = datetime.datetime.strptime(stamp, "%Y%m%d_%H%M%S") + datetime.timedelta(seconds=round(secs))
    return d.strftime("%Y%m%d_%H%M%S")


def robot_clock(data: str) -> Optional[float]:
    """The robot's clock offset from UTC (s): the file stamps are its local time, epoch times aren't. Read
    off the eyes' raw captures (folder stamp vs the epoch in raw/look.json), to the quarter hour."""
    for d in sorted(glob.glob(os.path.join(data, "eyes", "*", "raw", "look.json")), reverse=True):
        t = (_read_json(d) or {}).get("t")
        s = os.path.basename(os.path.dirname(os.path.dirname(d)))
        if isinstance(t, (int, float)) and re.match(r"^\d{8}_\d{6}$", s):
            local = datetime.datetime.strptime(s, "%Y%m%d_%H%M%S").replace(tzinfo=datetime.timezone.utc).timestamp()
            return round((local - t) / 900) * 900
    return None


def robot_time(t: float, off: Optional[float]) -> str:
    """An epoch time on the robot's clock (as the file stamps are), or UTC when the offset is unknown."""
    d = datetime.datetime.fromtimestamp(t + (off or 0), datetime.timezone.utc)
    return d.strftime("%Y-%m-%d %H:%M:%S") + ("" if off is not None else " UTC")


def _read_json(p: str) -> Any:
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ---- geometry ------------------------------------------------------------------------------------
def _quat_mat(q_xyzw) -> np.ndarray:
    x, y, z, w = [float(v) for v in q_xyzw]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def lidar_points(snap: str, max_range: float = 8.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Every saved sweep of both chassis LiDARs (lidar_static.npz: PointCloud2 bytes, x y z float32 at
    the offsets lidar_meta.json gives) -> (N, 3) float32 in base_link, with what was done."""
    meta = _read_json(os.path.join(snap, "lidar_meta.json")) or {}
    ext = _read_json(os.path.join(snap, "sensor_extrinsics.json")) or {}
    z = np.load(os.path.join(snap, "lidar_static.npz"))
    out, note = [], {"frame": "base_link", "from": {}, "sweeps": {}}
    for side, key in (("front", "kChassisFrontLidarToBaseLink"), ("back", "kChassisBackLidarToBaseLink")):
        m, e = meta.get(side), ext.get(key)
        if not m or not e:
            continue
        step = int(m["point_step"])
        off = {f[0]: int(f[1]) for f in m["fields"]}
        R, t = _quat_mat(e["q_xyzw"]), np.asarray(e["t"], float)
        names = sorted((k for k in z.files if re.match(rf"^{side}_\d+$", k)), key=lambda k: int(k.split("_")[1]))
        n = 0
        for k in names:
            b = z[k]
            b = b[: len(b) // step * step].reshape(-1, step)
            xyz = np.stack([b[:, off[a]:off[a] + 4].copy().view("<f4")[:, 0] for a in "xyz"], 1).astype(float)
            ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0) & (np.linalg.norm(xyz, axis=1) < max_range)
            out.append(xyz[ok] @ R.T + t)
            n += int(ok.sum())
        note["from"][side] = key
        note["sweeps"][side] = {"n": len(names), "points": n}
    pts = np.concatenate(out).astype(np.float32) if out else np.zeros((0, 3), np.float32)
    note["points"] = int(len(pts))
    return pts, note


def _box_edges(cx: float, cy: float, z0: float, sx: float, sy: float, sz: float, yaw: float = 0.0) -> List[np.ndarray]:
    """The 12 edges of a box (centre x/y, bottom z0, full sizes, yaw about z), floor frame."""
    c, s = np.cos(yaw), np.sin(yaw)
    corners = []
    for dz in (0.0, sz):
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, y = dx * sx / 2, dy * sy / 2
            corners.append((cx + c * x - s * y, cy + s * x + c * y, z0 + dz))
    P = np.array(corners)
    idx = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [np.array([P[a], P[b]]) for a, b in idx]


def _circle_edges(cx: float, cy: float, z0: float, r: float, h: float, n: int = 24) -> List[np.ndarray]:
    a = np.linspace(0, 2 * np.pi, n + 1)
    ring = lambda z: np.c_[cx + r * np.cos(a), cy + r * np.sin(a), np.full(n + 1, z)]  # noqa: E731
    out = [ring(z0), ring(z0 + h)]
    for k in range(0, n, n // 4):
        out.append(np.array([[cx + r * np.cos(a[k]), cy + r * np.sin(a[k]), z0], [cx + r * np.cos(a[k]), cy + r * np.sin(a[k]), z0 + h]]))
    return out


def scene_shapes(scene: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The scene as wireframes (floor frame): what robot3d.ts draws, placed the same way (items and the
    bin stand on the table top unless they say their z; obstacles are centre + full size)."""
    out: List[Dict[str, Any]] = []
    T = scene.get("table") or None
    top = float(T["height"]) if T else 0.0
    if T:
        x0, x1 = float(T["near_x"]), float(T["near_x"]) + float(T["depth"])
        y0, y1 = float(T["y"]) - float(T["length"]) / 2, float(T["y"]) + float(T["length"]) / 2
        out.append({"name": "table", "kind": "table", "lines": [np.array([[x0, y0, top], [x1, y0, top], [x1, y1, top], [x0, y1, top], [x0, y0, top]])]})
    B = scene.get("bin") or None
    if B:
        sx, sy, h = [float(v) for v in B["size"]]
        out.append({"name": "bin", "kind": "bin", "lines": _box_edges(float(B["x"]), float(B["y"]), float(B["z"]) if B.get("z") is not None else top, sx, sy, h, float(B.get("yaw") or 0))})
    for it in scene.get("items") or []:
        d = [float(v) for v in it.get("dims") or [0.05, 0.05, 0.05]]
        shape = it.get("shape") or "box"
        if shape == "cylinder":
            lines = _circle_edges(float(it["x"]), float(it["y"]), top, d[0], d[1])
        elif shape == "sphere":
            lines = _circle_edges(float(it["x"]), float(it["y"]), top, d[0], 2 * d[0])
        else:
            dx, dy, dz = d[0], d[1] if len(d) > 1 else d[0], d[2] if len(d) > 2 else d[0]
            lines = _box_edges(float(it["x"]), float(it["y"]), top, dx, dy, dz, float(it.get("yaw") or 0))
        out.append({"name": it.get("name"), "kind": "item", "lines": lines})
    for o in scene.get("obstacles") or []:
        sx, sy, sz = [float(v) for v in o["size"]]
        out.append({"name": o.get("name"), "kind": "obstacle", "lines": _box_edges(float(o["x"]), float(o["y"]), float(o["z"]) - sz / 2, sx, sy, sz)})
    return out


def head_lens() -> Optional[List[float]]:
    """The head colour camera's lens (the profile's: what the eyes project with)."""
    import yaml

    try:
        return list(yaml.safe_load(open(PROFILE))["cameras"]["head_color"]["distortion"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def project_shapes(shapes: List[Dict[str, Any]], T: np.ndarray, K, lens, size, seg: int = 10) -> List[Dict[str, Any]]:
    """Each shape's lines in the image (pixels): every edge cut into `seg` pieces (the lens bends lines),
    the parts behind the camera or far out of the picture dropped. -> [{name, kind, lines: [[[u, v], ...]]}]."""
    from roplay.perception.camera import project

    w, h = size
    out = []
    for s in shapes:
        polys = []
        for L in s["lines"]:
            pts = np.concatenate([np.linspace(L[i], L[i + 1], seg, endpoint=i == len(L) - 2) for i in range(len(L) - 1)])
            uv, z = project(pts, T, tuple(K), lens)
            cur: List[List[float]] = []
            for (u, v), zz in zip(uv, z):
                ok = zz > 0.05 and np.isfinite(u) and np.isfinite(v) and -w < u < 2 * w and -h < v < 2 * h
                if ok:
                    cur.append([round(float(u), 1), round(float(v), 1)])
                elif cur:
                    if len(cur) > 1:
                        polys.append(cur)
                    cur = []
            if len(cur) > 1:
                polys.append(cur)
        if polys:
            out.append({"name": s["name"], "kind": s["kind"], "lines": polys})
    return out


def depth_png(depth: np.ndarray, lo: float = 0.3, hi: float = 2.5, scale: float = 0.001) -> bytes:
    """The depth image coloured near (red) -> far (blue), no reading black."""
    from PIL import Image

    z = depth.astype(float) * scale
    x = np.clip((z - lo) / (hi - lo), 0, 1)
    # turbo, reversed so near is warm (Mikhailov's polynomial fit)
    t = 1 - x
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    rgb = (np.clip(np.stack([r, g, b], -1), 0, 1) * 255).astype(np.uint8)
    rgb[(depth == 0) | (depth >= 65535)] = 0
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    return buf.getvalue()


PALETTE = [(37, 99, 235), (22, 163, 74), (217, 119, 6), (147, 51, 234), (8, 145, 178), (219, 39, 119), (101, 163, 13),
           (234, 88, 12), (79, 70, 229), (5, 150, 105), (202, 138, 4), (190, 24, 93)]


def unpack_masks(path: str) -> Dict[str, np.ndarray]:
    """masks.npz: each object's mask packed to bits (np.packbits of the flat image), `_shape` its size."""
    z = np.load(path)
    shape = tuple(int(v) for v in z["_shape"])
    n = shape[0] * shape[1]
    return {k: np.unpackbits(z[k])[:n].reshape(shape).astype(bool) for k in z.files if not k.startswith("_")}


def masks_png(masks: Dict[str, np.ndarray], chosen: Optional[str]) -> bytes:
    from PIL import Image

    if not masks:
        img = np.zeros((1, 1, 4), np.uint8)
    else:
        shape = next(iter(masks.values())).shape
        img = np.zeros(shape + (4,), np.uint8)
        for i, (k, m) in enumerate(sorted(masks.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0))):
            col = (220, 38, 38) if k == chosen else PALETTE[i % len(PALETTE)]
            img[m] = (*col, 150 if k == chosen else 110)
            edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
            img[edge] = (*col, 255)
    buf = io.BytesIO()
    Image.fromarray(img, "RGBA").save(buf, "PNG")
    return buf.getvalue()


def depth_cloud(depth: np.ndarray, T: np.ndarray, K, lens, reading: Dict[str, Any], stride: int = 3,
                max_range: float = 3.0) -> np.ndarray:
    """The head depth as the eyes read it (eyes/scene.py build_scene, selfcal.head_cameras): registered to
    the colour image, so unprojected with the colour camera's pose T (floor frame), intrinsics and lens,
    the look's own depth correction (reading: depth_t_mm / depth_r_deg / depth_scale) on top. Floor frame.
    The robot's own body is not cut out here (the eyes cut it with the self-filter)."""
    from roplay.perception.camera import DepthReading
    from roplay.perception.eyes.selfcal import correction

    # T is the colour camera's corrected pose (raw @ colour correction); the depth reads on the raw pose
    # with its own correction: T_d = T @ inv(colour correction) @ depth correction
    raw = np.asarray(T, float) @ np.linalg.inv(correction(reading.get("color_t_mm") or (0, 0, 0), reading.get("color_r_deg") or (0, 0, 0)))
    Td = raw @ correction(reading.get("depth_t_mm") or (0, 0, 0), reading.get("depth_r_deg") or (0, 0, 0))
    dr = DepthReading(Td, tuple(K), tuple(lens) if lens else None, 0.001 * float(reading.get("depth_scale") or 1.0), registered=True)
    d = depth.copy()
    d[d >= 65535] = 0
    pts, _ = dr.points(d, stride=stride, max_range=max_range)
    return pts.astype(np.float32)


# ---- the index ---------------------------------------------------------------------------------------
def look_files(look_dir: str) -> Dict[str, Optional[str]]:
    """Where a look's files are: the eyes' own folder (<stamp>_look: head_color.jpg, head_depth.npy,
    masks.npz, look.json, result.json, pose_tf.json), else the raw capture (raw/look_*)."""
    sub = sorted(glob.glob(os.path.join(look_dir, "*_look")))
    d = sub[-1] if sub else None
    f = lambda *names: next((p for p in names if p and os.path.isfile(p)), None)  # noqa: E731
    j = lambda n: os.path.join(d, n) if d else None  # noqa: E731
    return {"dir": d, "scene": f(os.path.join(look_dir, "scene.yaml")), "marked": f(os.path.join(look_dir, "marked.png")),
            "color": f(j("head_color.jpg"), os.path.join(look_dir, "raw", "look_head_color.jpg")),
            "depth": f(j("head_depth.npy"), os.path.join(look_dir, "raw", "look_head_depth.npy")),
            "masks": f(j("masks.npz")), "look": f(j("look.json")), "result": f(j("result.json"), os.path.join(look_dir, "result.json")),
            "pose": f(j("pose_tf.json"), os.path.join(look_dir, "raw", "look.json")),
            "left": f(os.path.join(look_dir, "raw", "look_left_wrist_color.jpg")), "right": f(os.path.join(look_dir, "raw", "look_right_wrist_color.jpg"))}


def build_index(data: str) -> Dict[str, Any]:
    """Everything saved under a $ROPLAY_DATA copy, newest first: [{kind, name, stamp, title, ...}]."""
    entries: List[Dict[str, Any]] = []
    look_stamp = lambda p: (re.search(r"/eyes/(\d{8}_\d{6})/", p or "") or [None, None])[1]  # noqa: E731

    # eyes looks
    for d in sorted(glob.glob(os.path.join(data, "eyes", "*"))):
        s = os.path.basename(d)
        if not re.match(r"^\d{8}_\d{6}$", s) or not os.path.isdir(d):
            continue
        lf = look_files(d)
        said = Console._look_said(d) if lf["scene"] else {}
        r = said.get("result") or {}
        entries.append({"kind": "look", "name": s, "stamp": s, "phrase": said.get("phrase"), "chosen": said.get("chosen"),
                        "ok": bool(lf["scene"]), "secs": r.get("secs"),
                        "title": (f"“{said['phrase']}” → {said.get('chosen') or '?'}" if said.get("phrase") else
                                  "look" if lf["scene"] else "look (no scene written)")})
    # pick_place runs
    for p in sorted(glob.glob(os.path.join(data, "a1", "*.json"))):
        n = os.path.basename(p)
        if Console._sidecar(n):
            continue
        x = _read_json(p)
        if not isinstance(x, dict):
            continue
        reh, real = x.get("rehearsal") or {}, x.get("real") or {}
        sc = x.get("scene_file") or (x.get("argv") or [None])[0]
        e = {"kind": "pick", "name": f"a1/{n}", "stamp": text_stamp(x.get("t")) or stamp_of(n), "item": x.get("item"),
             "look": look_stamp(sc if isinstance(sc, str) else ""), "arms": x.get("arms"),
             "rehearsal_ok": reh.get("ok") if reh else None, "why": reh.get("why"),
             "real": bool(real), "real_ok": real.get("ok") if real else None, "verdict": real.get("verdict") if real else None,
             "traj": f"a1/{x['traj_file']}" if x.get("traj_file") and os.path.isfile(os.path.join(data, "a1", x["traj_file"])) else None,
             "gate": f"a1/{x['gate_file']}" if x.get("gate_file") and os.path.isfile(os.path.join(data, "a1", x["gate_file"])) else None}
        e["title"] = f"{x.get('item')} · rehearsal {'PASS' if e['rehearsal_ok'] else 'FAIL' if reh else '—'}" + \
            (f" · real {e['verdict'] or ('ok' if e['real_ok'] else 'failed')}" if real else "")
        entries.append(e)
    # logs: which a4 record each names
    logs: Dict[str, Dict[str, Any]] = {}
    for d in LOG_DIRS:
        for p in sorted(glob.glob(os.path.join(data, d, "*.log"))):
            n = os.path.basename(p)
            try:
                txt = open(p, errors="replace").read()
            except OSError:
                continue
            names = sorted(set(re.findall(r"/a4/([\w.-]+\.json)", txt)))
            logs[f"{d}/{n}"] = {"name": f"{d}/{n}", "stamp": stamp_of(n), "a4": names, "lines": txt.count("\n"), "size": len(txt)}
    grips = []
    try:
        for line in open(os.path.join(data, "a3", "grips.jsonl")):
            try:
                grips.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    used = set()
    for p in sorted(glob.glob(os.path.join(data, "a4", "*.json"))):
        n = os.path.basename(p)
        x = _read_json(p)
        if not isinstance(x, dict):
            continue
        out = x.get("out") if isinstance(x.get("out"), dict) else {}
        looks = [look_stamp(lk.get("scene") or "") for lk in out.get("looks") or [] if isinstance(lk, dict)]
        # the session's start ("t") and end (start + wall time; the file's own stamp is its start or end,
        # depending on the version that wrote it)
        t0 = text_stamp(x.get("t"))
        t1 = shift_stamp(t0, x["wall_s"]) if t0 and isinstance(x.get("wall_s"), (int, float)) else max(t0 or "", stamp_of(n) or "") or None
        mine = [k for k, v in logs.items() if n in v["a4"]]
        used.update(mine)
        heard = [t.get("heard") for t in x.get("turns") or [] if isinstance(t, dict) and t.get("heard")]
        e = {"kind": "voice", "name": f"a4/{n}", "stamp": t0 or t1, "end": t1, "persona": x.get("persona"),
             "real": bool(x.get("real")), "live": bool(x.get("live")), "turns": len(x.get("turns") or []), "heard": heard[:3],
             "looks": [s for s in looks if s] + ([look_stamp(x["scene_file"])] if isinstance(x.get("scene_file"), str) and look_stamp(x["scene_file"]) else []),
             "rehearsals": [[r.get("item"), bool(r.get("ok"))] for r in x.get("rehearsals") or [] if isinstance(r, dict)],
             "logs": mine,
             "grips": [g for g in grips if t0 and t1 and t0 <= (text_stamp(g.get("t")) or "") <= t1]}
        e["title"] = (f"“{heard[0]}”" if heard else "no request heard") + (f" +{len(heard) - 1}" if len(heard) > 1 else "")
        entries.append(e)
    for k, v in logs.items():
        if k not in used:
            entries.append({"kind": "log", "name": k, "stamp": v["stamp"], "lines": v["lines"],
                            "title": f"{k.split('/')[0]} log · {v['lines']} lines" + (" (voice loop)" if k.startswith("logs/") else "")})
    snaps, off = [], robot_clock(data)
    for d in sorted(glob.glob(os.path.join(data, "snap_*"))):
        if os.path.isfile(os.path.join(d, "lidar_static.npz")) and os.path.isfile(os.path.join(d, "sensor_extrinsics.json")):
            pt = _read_json(os.path.join(d, "pose_tf.json")) or {}
            t = pt.get("t")
            snaps.append({"name": os.path.basename(d), "t": t,
                          "when": robot_time(t, off) if isinstance(t, (int, float)) else None,
                          "joints": pt.get("joints")})
    entries.sort(key=lambda e: e.get("stamp") or "", reverse=True)
    return {"root": data, "entries": entries, "snaps": snaps, "grips": grips}


# ---- one recorded session on one clock (the next console's Replay) ----------------------------------------
def stamp_epoch(stamp: Optional[str]) -> Optional[float]:
    """20261205_124507 -> epoch s, read as local time (voicelog.parse reads the log lines' times the same way)."""
    try:
        return time.mktime(time.strptime(stamp or "", "%Y%m%d_%H%M%S"))
    except ValueError:
        return None


def _pick_files(data: str) -> List[Tuple[str, str, Optional[float]]]:
    """(name as /runs serves it, path, start epoch) of every pick record: pick_place's a1 and a live session's a4/picks."""
    out = []
    for k in ("a1", "a4/picks"):
        for p in sorted(glob.glob(os.path.join(data, k, "*.json"))):
            n = os.path.basename(p)
            if Console._sidecar(n):
                continue
            out.append((f"{k}/{n}", p, stamp_epoch(stamp_of(n))))
    return out


def session_window(data: str, name: str) -> Dict[str, Any]:
    """A session (a4 voice session or a1 pick run) as times: {kind, t0, t1, run} (epoch s)."""
    if not re.match(r"^(a1|a4|a4/picks)/[\w.-]+\.json$", name or "") or ".." in name:
        raise web.HTTPNotFound()
    p = os.path.join(data, name)
    x = _read_json(p)
    if not isinstance(x, dict):
        raise web.HTTPNotFound()
    t0 = stamp_epoch(text_stamp(x.get("t")) or stamp_of(os.path.basename(name)))
    if t0 is None:
        t0 = os.path.getmtime(p)
    wall = x.get("wall_s")
    if not isinstance(wall, (int, float)):
        reh, real = x.get("rehearsal") or {}, x.get("real") or {}
        wall = (real.get("wall_s") if isinstance(real, dict) else None) or ((reh.get("timing") or {}).get("wall_s") if isinstance(reh, dict) else None) or 120
    t1 = max(t0 + float(wall), stamp_epoch(stamp_of(os.path.basename(name))) or t0)
    return {"kind": "voice" if name.startswith("a4/") and not name.startswith("a4/picks/") else "pick", "t0": t0, "t1": t1, "run": x}


def session_timeline(data: str, name: str, logs: Optional[List[str]] = None) -> Dict[str, Any]:
    """The session's log lines, looks and picks between its start and end (see the module doc)."""
    from roplay.runtime.g2.console import voicelog

    w = session_window(data, name)
    t0, t1 = w["t0"], w["t1"]
    lines: List[Dict[str, Any]] = []
    if w["kind"] == "voice":
        base = os.path.basename(name)
        if logs is None:  # the voice loop's logs that name this session (logs/live_*.log), as /replay/index finds them
            logs = []
            for p in sorted(glob.glob(os.path.join(data, "logs", "*.log"))):
                try:
                    if base in open(p, errors="replace").read():
                        logs.append(p)
                except OSError:
                    pass
        for p in logs:
            try:
                for ln in open(p, errors="replace"):
                    q = voicelog.parse(ln)
                    if q is None:
                        continue
                    if q["at"] is None:
                        if lines:
                            lines.append(q)  # a traceback's body: with the line before it
                        continue
                    if t0 - 5 <= q["at"] <= t1 + 5:
                        lines.append(q)
            except OSError:
                pass
    looks = []
    for d in sorted(glob.glob(os.path.join(data, "eyes", "*"))):
        s = os.path.basename(d)
        at = stamp_epoch(s)
        if at is None or not os.path.isfile(os.path.join(d, "scene.yaml")):
            continue
        if at <= t1:
            looks.append({"stamp": s, "at": at})
    before = [lk for lk in looks if lk["at"] < t0]
    looks = before[-1:] + [lk for lk in looks if lk["at"] >= t0]
    picks = []
    for n, p, at in _pick_files(data):
        if at is None or not (t0 - 1 <= at <= t1 + 1):
            continue
        x = _read_json(p) or {}
        reh, real = x.get("rehearsal") or {}, x.get("real") or {}
        picks.append({"name": n, "at": at, "item": x.get("item"), "ok": (real.get("ok") if real else reh.get("ok")) if isinstance(reh, dict) else None})
    run = w["run"]
    return {"name": name, "kind": w["kind"], "t0": t0, "t1": t1, "lines": lines, "looks": looks, "picks": picks,
            "persona": run.get("persona"), "scenario": run.get("scenario") or run.get("role"), "real": bool(run.get("real"))}


def world_at(console, name: str, at: float) -> Dict[str, Any]:
    """Console v3's world message as it stood at `at` in a session: the newest look by then, the newest pick record by
    then (inside the session), the session's safety so far (its record's, the end's: the copy has no history of it)."""
    from roplay.runtime.g2.console.v3 import pick_summary

    data = console.data
    w = session_window(data, name)
    look = None
    for d in sorted(glob.glob(os.path.join(data, "eyes", "*")), reverse=True):
        s = os.path.basename(d)
        t = stamp_epoch(s)
        if t is not None and t <= at and os.path.isfile(os.path.join(d, "scene.yaml")):
            said = console._look_said(d)
            look = {"stamp": s, "mtime": t, "phrase": said.get("phrase"), "chosen": said.get("chosen"), "times": console.look_times(d)}
            break
    pick = None
    for n, p, t in reversed(_pick_files(data)):
        if t is not None and w["t0"] - 1 <= t <= at:
            x = _read_json(p)
            if isinstance(x, dict) and ("rehearsal" in x or "scene" in x):
                pick = pick_summary(n, x, t)
                break
    sess = None
    if w["kind"] == "voice":
        x = w["run"]
        s = x.get("safety_now") if isinstance(x.get("safety_now"), dict) else ((x.get("out") or {}).get("safety") if isinstance(x.get("out"), dict) else None)
        sess = {"name": name, "mtime": w["t1"], "live": False, "real": bool(x.get("real")), "closed": True,
                "rehearsals": [{"item": r.get("item"), "ok": r.get("ok")} for r in x.get("rehearsals") or [] if isinstance(r, dict)][-20:],
                "safety": {k: s.get(k) for k in ("commands_checked", "top_speed_rad_s", "speed_cap_rad_s", "clipped_ticks", "tube_max_mrad",
                                                 "plan_gap_max_mrad", "ticks", "ticks_near_watchdog", "tick_late_max_ms")} if isinstance(s, dict) else None,
                "violations": len((s or {}).get("violations") or []) if isinstance(s, dict) else 0}
    return {"t": "world", "at": at, "look": look, "looking": None, "pick": pick, "session": sess, "replay": True}


# ---- the server side -----------------------------------------------------------------------------------
class Replay(Console):
    """The console's read-only handlers (runs, looks) over a copy of $ROPLAY_DATA, plus the replay ones.
    Console.__init__ is not run: no settings, no feed, no voice, no gate files."""

    def __init__(self, data: str):  # noqa: super-init-not-called (on purpose: nothing live)
        self.data = os.path.abspath(os.path.expanduser(data))
        self.clients: set = set()
        self._index: Optional[Tuple[float, Dict[str, Any]]] = None
        self._cache: Dict[Tuple[str, str], bytes] = {}
        self.ramp = Ramp(self.data, repo=None, local_path=self.local_path, writable=False)  # notes: read-only

    def local_path(self, p: Optional[str]) -> Optional[str]:
        if isinstance(p, str) and (p == SRC_ROOT or p.startswith(SRC_ROOT + "/")):
            return self.data + p[len(SRC_ROOT):]
        return p

    def index_now(self) -> Dict[str, Any]:
        if self._index is None or time.time() - self._index[0] > 30:
            self._index = (time.time(), build_index(self.data))
        return self._index[1]

    # -- the sockets: a closed gate, every command refused, no robot data
    def gate(self) -> Dict[str, Any]:
        return {"t": "gate", "state": REPLAY_GATE, "since": None, "active": None, "now": time.time()}

    async def ws(self, request: web.Request) -> web.StreamResponse:
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not connect")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1 << 16)
        await ws.prepare(request)
        await ws.send_str(json.dumps({**self.gate(), "t": "hello", "replay": self.data, "personas": [], "scenarios": [],
                                      "lines": [], "log_path": "", "llm": "", "model": model_name(), "start_joints": None}))
        await ws.send_str(json.dumps({"t": "session", "live": False, "busy": None, "state": "off", "steps": []}))
        self.clients.add(ws)

        async def tick():  # the link stays "up": the page reads a quiet link as lost
            while not ws.closed:
                await ws.send_str(json.dumps(self.gate()))
                await asyncio.sleep(0.5)

        t = asyncio.create_task(tick())
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if m.get("cmd") == "hb":
                    await ws.send_str(json.dumps({"t": "pong", "ts": m.get("ts")}))
                elif m.get("cmd"):
                    await ws.send_str(json.dumps({"t": "log", "line": {"at": time.time(), "src": "console", "lvl": "warn",
                                                                        "text": f"{str(m['cmd']).upper()} refused: replay, no robot"}}))
        finally:
            t.cancel()
            self.clients.discard(ws)
        return ws

    async def feed_ws(self, request: web.Request) -> web.StreamResponse:
        if not origin_ok(request.headers.get("Origin"), request.headers.get("Host")):
            return web.Response(status=403, text="console: other origins may not connect")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1 << 14)
        await ws.prepare(request)
        async for _ in ws:  # what the page wants is ignored: there is no robot
            pass
        return ws

    # -- the replay endpoints
    async def index_h(self, request: web.Request) -> web.StreamResponse:
        return web.json_response(self.index_now(), headers={"Cache-Control": "no-store"})

    def _look_dir(self, stamp: str) -> str:
        if not re.match(r"^\d{8}_\d{6}$", stamp or ""):
            raise web.HTTPNotFound()
        d = os.path.join(self.data, "eyes", stamp)
        if not os.path.isdir(d):
            raise web.HTTPNotFound()
        return d

    def look_detail(self, stamp: str) -> Dict[str, Any]:
        import yaml

        d = self._look_dir(stamp)
        lf = look_files(d)
        out: Dict[str, Any] = {"stamp": stamp, "when": stamp_text(stamp),
                               "files": {k: bool(v) for k, v in lf.items() if k != "dir"}}
        said = Console._look_said(d) if lf["scene"] else {}
        out.update({k: v for k, v in said.items() if k != "result"})
        out["result"] = _read_json(lf["result"]) if lf["result"] else None
        scene = None
        if lf["scene"]:
            try:
                scene = yaml.safe_load(open(lf["scene"]))
            except (OSError, yaml.YAMLError) as e:
                out["error"] = f"scene.yaml: {e}"
        out["scene"] = scene
        lk = _read_json(lf["look"]) if lf["look"] else None
        if isinstance(lk, dict):
            out["look"] = {k: lk.get(k) for k in ("t", "source", "n_depth_frames", "reading", "twin")}
            out["surfaces"] = [{k: s.get(k) for k in ("label", "height", "near_x", "near_edge_seen", "normal", "n_points")} for s in lk.get("surfaces") or []]
            out["regions"] = lk.get("regions") or []
            out["look_extra"] = {k: v for k, v in lk.items() if k not in ("surfaces", "regions", "reading", "t", "source", "version", "n_depth_frames", "twin")}
        pose = _read_json(lf["pose"]) if lf["pose"] else None
        out["joints"] = (pose or {}).get("joints")
        out["times"] = self.look_times(d) if lf["scene"] else None  # the look's per-stage times (eyes/timing)
        view = next((v for v in (scene or {}).get("views") or [] if v.get("source") == "head"), None)
        if view:
            lens = head_lens()
            out["view"] = {"T": view["T"], "intrinsics": view["intrinsics"], "size": view.get("size") or [640, 400],
                           "lens": lens, "frame": "head colour camera (optical: x right, y down, z ahead) -> floor"}
            out["overlay"] = project_shapes(scene_shapes(scene), np.asarray(view["T"], float), view["intrinsics"], lens,
                                            view.get("size") or [640, 400])
        if lf["masks"]:
            try:
                m = unpack_masks(lf["masks"])
                out["masks"] = []
                for i, (k, v) in enumerate(sorted(m.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0))):
                    vv, uu = np.nonzero(v)
                    col = (220, 38, 38) if k == out.get("chosen") else PALETTE[i % len(PALETTE)]
                    out["masks"].append({"name": k, "px": int(v.sum()), "color": "#%02x%02x%02x" % col,
                                         "at": [float(uu.mean()), float(vv.min())] if len(uu) else None})
            except (OSError, ValueError, KeyError) as e:
                out["masks_error"] = str(e)
        return out

    async def look_h(self, request: web.Request) -> web.StreamResponse:
        return web.json_response(self.look_detail(request.match_info["stamp"]), headers={"Cache-Control": "no-store"})

    async def look_file(self, request: web.Request) -> web.StreamResponse:
        stamp, what = request.match_info["stamp"], request.match_info["what"]
        d = self._look_dir(stamp)
        lf = look_files(d)
        file_for = {"color.jpg": "color", "marked.png": "marked", "left.jpg": "left", "right.jpg": "right"}
        if what in file_for:
            p = lf[file_for[what]]
            if not p:
                raise web.HTTPNotFound()
            return web.FileResponse(p, headers={"Cache-Control": "max-age=3600"})
        key = (stamp, what)
        if key not in self._cache:
            body = await asyncio.get_running_loop().run_in_executor(None, self._render, d, lf, what)
            if body is None:
                raise web.HTTPNotFound()
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = body
        ct = "image/png" if what.endswith(".png") else "application/octet-stream"
        return web.Response(body=self._cache[key], content_type=ct, headers={"Cache-Control": "max-age=3600"})

    def _render(self, d: str, lf: Dict[str, Optional[str]], what: str) -> Optional[bytes]:
        import yaml

        if what == "depth.png" and lf["depth"]:
            return depth_png(np.load(lf["depth"]))
        if what == "masks.png" and lf["masks"]:
            said = Console._look_said(d) if lf["scene"] else {}
            return masks_png(unpack_masks(lf["masks"]), said.get("chosen"))
        if what == "cloud.bin" and lf["depth"] and lf["scene"]:
            scene = yaml.safe_load(open(lf["scene"])) or {}
            view = next((v for v in scene.get("views") or [] if v.get("source") == "head"), None)
            if not view:
                return None
            lk = _read_json(lf["look"]) if lf["look"] else None
            reading = (lk or {}).get("reading") or {"registered": True}
            return depth_cloud(np.load(lf["depth"]), np.asarray(view["T"], float), view["intrinsics"], head_lens(), reading).tobytes()
        return None

    async def lidar_h(self, request: web.Request) -> web.StreamResponse:
        name = request.match_info["snap"]
        d = os.path.join(self.data, name)
        if not re.match(r"^snap_[\w-]+$", name) or not os.path.isfile(os.path.join(d, "lidar_static.npz")):
            raise web.HTTPNotFound()
        key = (name, "lidar")
        if key not in self._cache:
            pts, note = await asyncio.get_running_loop().run_in_executor(None, lidar_points, d)
            self._cache[key] = pts.tobytes()
            self._cache[(name, "lidar_note")] = json.dumps(note).encode()
        return web.Response(body=self._cache[key], content_type="application/octet-stream",
                            headers={"Cache-Control": "max-age=3600", "X-Frame": "base_link",
                                     "X-Note": self._cache[(name, "lidar_note")].decode()})

    async def session_h(self, request: web.Request) -> web.StreamResponse:
        name = request.query.get("name", "")
        logs = None
        e = next((e for e in self.index_now()["entries"] if e.get("name") == name), None)
        if e is not None and e.get("kind") == "voice":
            mine = [x for x in e.get("logs") or [] if x.startswith("logs/")] or list(e.get("logs") or [])
            logs = [os.path.join(self.data, x) for x in mine]
        out = await asyncio.get_running_loop().run_in_executor(None, session_timeline, self.data, name, logs)
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    async def world_h(self, request: web.Request) -> web.StreamResponse:
        try:
            at = float(request.query.get("at", "nan"))
        except ValueError:
            raise web.HTTPBadRequest(text="at: epoch seconds")
        if at != at:
            raise web.HTTPBadRequest(text="at: epoch seconds")
        out = await asyncio.get_running_loop().run_in_executor(None, world_at, self, request.query.get("name", ""), at)
        return web.Response(text=json.dumps(out, separators=(",", ":"), default=str), content_type="application/json",
                            headers={"Cache-Control": "no-store"})

    async def log_h(self, request: web.Request) -> web.StreamResponse:
        d, n = request.match_info["dir"], request.match_info["name"]
        p = os.path.join(self.data, d, n)
        if d not in LOG_DIRS or not FILE.match(n) or n.startswith(".") or not os.path.isfile(p):
            raise web.HTTPNotFound()
        return web.FileResponse(p, headers={"Cache-Control": "no-store", "Content-Type": "text/plain; charset=utf-8"})


def make_replay_app(data: str) -> web.Application:
    c = Replay(data)
    if not os.path.isdir(c.data):
        raise SystemExit(f"replay: no such folder {c.data}")
    app = web.Application()
    for path, h in (("/", c.index), ("/v2", c.index), ("/runs", c.runs), ("/runs/{name}", c.run_file),
                    ("/runs/{dir}/{name:.+}", c.run_file), ("/looks", c.looks), ("/looks/{stamp}", c.look),
                    ("/looks/{stamp}/marked.png", c.look_png), ("/ws", c.ws), ("/feed", c.feed_ws),
                    ("/static/{name}", c.static), ("/replies/{name}", c.reply_wav),
                    ("/replay/index", c.index_h), ("/replay/look/{stamp}", c.look_h),
                    ("/replay/look/{stamp}/{what}", c.look_file), ("/replay/lidar/{snap}", c.lidar_h),
                    ("/replay/log/{dir}/{name}", c.log_h), ("/ramp", c.ramp_h),
                    ("/replay/session", c.session_h), ("/replay/world", c.world_h)):
        app.router.add_get(path, h)
    app.router.add_post("/ramp/note", c.ramp_note)  # refused: a replay writes nothing
    from roplay.runtime.g2.console import v3  # console v3 over the copy too (read-only files; no live data)

    v3.install(app, c)

    async def close_clients(app):
        for ws in list(c.clients):
            await ws.close()

    app.on_shutdown.append(close_clients)
    app["console"] = c
    return app
