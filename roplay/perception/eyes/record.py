"""Every look saved as data: one folder per look, enough to replay the eyes on it later, grade them,
show them in the console and train on them.

    d = save_look(ov, phrase="the red can", hits=hits, chosen="obj_2")   # right after find()
    add_result(d, ok=True, why="done", pick="done", drop="done")         # after the pick (or the rehearsal)
    frames, look = load_look(d)                                          # replay: build_scene(frames) ...

Folder: $ROPLAY_DATA/looks/<YYYYmmdd_HHMMSS_mmm>[_<tag>]/
    head_color.jpg   head colour (q95)            head_depth.npy  depth, uint16 mm (median of the frames)
    pose_tf.json     {"joints": {...}}            masks.npz       one bool HxW mask per object id (packed)
    look.json        reading (how the head depth was read: registered, corrections, source), twin (rendered
                     frames), surfaces, regions, objects (the items), scenery (seen, not items: eyes/tidy.py, with
                     why), merged (pieces joined to their parent), bin, unexplained, timings (seconds per stage:
                     scene_* / objects_* from build_scene / look_objects; eyes_scene.py adds the whole look's,
                     capture to write, via add_timings), calls (segmenter / VLM calls: n, s), phrase, hits,
                     chosen, meta
    result.json      what happened next (add_result; merged, so rehearsal then real run both land here)
The first three are the snapshot layout `load_head_frames` already reads, so a saved look replays with
`build_scene(load_head_frames(d))` like any other.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from roplay.perception.eyes.scene import HeadFrames, load_head_frames

VERSION = 1


def looks_root() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / "looks"


def _r(x, n=4):
    return [round(float(v), n) for v in x]


def _jsonable(x: Any) -> Any:
    if is_dataclass(x):
        return {k: _jsonable(v) for k, v in asdict(x).items()}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def describe(ov) -> Dict[str, Any]:
    from roplay.perception.eyes.tidy import describe_scenery

    """What the eyes concluded, as plain JSON (no point clouds: those come back from the frames)."""
    v = ov.scene
    surfaces = [dict(label=s.label, height=round(s.height, 4), near_x=round(s.near_x, 4), near_edge_seen=s.near_edge_seen,
                     normal=_r(s.normal), n_points=int(s.n_points), polygon=[_r(p, 3) for p in s.polygon],
                     yaw_deg=round(float(np.degrees(getattr(s, "yaw", 0.0) or 0.0)), 2),
                     residual_mm=round(float(getattr(s, "residual_m", 0.0) or 0.0) * 1e3, 2),
                     edge=_jsonable(getattr(s, "edge", None) or {}), patches=_jsonable(getattr(s, "patches", None) or {}),
                     work=s is v.work_surface)
                for s in v.surfaces]
    regions = [dict(rid=r.rid, surface=r.surface, lo=_r(r.lo), hi=_r(r.hi), height=round(r.height, 4), n_points=len(r.points),
                    box2d=list(map(int, r.box2d)), structure=bool(r.structure), touches_robot=round(float(r.touches_robot), 3))
               for r in v.regions]
    objects = [dict(oid=o.oid, label=o.label, shape=o.shape, pose=_r(o.pose), extents=_r(o.extents), fit_rms=round(o.fit_rms, 5),
                    score=round(float(o.score), 4), surface_z=round(o.surface_z, 4), colour=list(map(int, o.colour)),
                    flat=bool(o.flat), regions=list(map(int, o.regions)), n_points=len(o.points),
                    occluded_by=list(o.occluded_by), held=bool(o.held), about=_jsonable(o.about or {}),
                    box2d=_box(o.mask), **({"roundness": list(o.roundness)} if o.roundness else {}),
                    **({"fits": dict(o.fits)} if o.fits else {}))
               for o in ov.objects]
    b = ov.bin
    return dict(reading=_jsonable(getattr(v, "reading", {}) or {}), twin=bool(getattr(v.frames, "twin", False)),
                surfaces=surfaces, regions=regions, objects=objects, bin=b.oid if b is not None else None,
                unexplained=list(map(int, ov.unexplained)), scenery=describe_scenery(getattr(ov, "scenery", None) or []),
                merged=[list(p) for p in (getattr(ov, "tidy_note", None) or {}).get("merged", [])],
                checks=_jsonable(getattr(ov, "checks", None) or []),
                surface_choice=_jsonable(getattr(v, "surface_choice", None) or {}),
                health=_jsonable(getattr(v, "health", None) or {}),
                timings={**{f"scene_{k}": round(t, 4) for k, t in v.timings.items()},
                         **{f"objects_{k}": round(t, 4) for k, t in ov.timings.items()}})


def _box(m: np.ndarray) -> Tuple[int, int, int, int]:
    v, u = np.nonzero(m)
    return (int(u.min()), int(v.min()), int(u.max()), int(v.max())) if len(u) else (0, 0, 0, 0)


def save_look(ov, root: Optional[Path] = None, tag: str = "", phrase: Optional[str] = None,
              hits: Optional[Sequence] = None, chosen: Optional[str] = None, meta: Optional[Dict] = None) -> Path:
    """Write the look (`ObjectView` from look_objects, after any find) to a new folder; returns it."""
    from PIL import Image

    f: HeadFrames = ov.scene.frames
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    d = Path(root or looks_root()) / (stamp + (f"_{tag}" if tag else ""))
    d.mkdir(parents=True, exist_ok=False)
    Image.fromarray(f.color).save(d / "head_color.jpg", quality=95)
    np.save(d / "head_depth.npy", f.depth_median().astype(np.uint16))
    (d / "pose_tf.json").write_text(json.dumps({"joints": f.joints, "source": f.name, "twin": bool(f.twin)}, indent=1))
    every = list(ov.objects) + [o for o, _ in (getattr(ov, "scenery", None) or [])]  # scenery too: replays re-tidy
    np.savez_compressed(d / "masks.npz", **{o.oid: np.packbits(o.mask) for o in every},
                        _shape=np.array(f.color.shape[:2]))
    look = dict(version=VERSION, t=time.strftime("%Y-%m-%d %H:%M:%S"), source=f.name, n_depth_frames=len(f.depths),
                **describe(ov), phrase=phrase, hits=_jsonable(list(hits)) if hits is not None else None, chosen=chosen,
                meta=_jsonable(meta or {}))
    (d / "look.json").write_text(json.dumps(look, indent=1))
    return d


def add_result(d: Path, **result) -> Dict:
    """Merge what happened after the look (rehearsal, real pick, an operator's verdict) into result.json."""
    p = Path(d) / "result.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    if "reading" not in out and (Path(d) / "look.json").exists():  # how the eyes read the depth, with the outcome
        lk = json.loads((Path(d) / "look.json").read_text())
        out["reading"], out["twin"] = lk.get("reading", {}), lk.get("twin", False)
    out.update(_jsonable(result))
    out.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S"))
    p.write_text(json.dumps(out, indent=1))
    return out


def add_timings(d: Path, stages: Dict[str, float], calls: Optional[Dict] = None) -> None:
    """A look's per-stage times (eyes/timing.Stages, the whole look: capture to the last write) into
    look.json's `timings` (merged over what save_look wrote) and `calls`; nothing else in it changes."""
    p = Path(d) / "look.json"
    look = json.loads(p.read_text())
    look["timings"] = {**(look.get("timings") or {}), **_jsonable(stages)}
    if calls is not None:
        look["calls"] = _jsonable(calls)
    p.write_text(json.dumps(look, indent=1))


def load_look(d: Path) -> Tuple[HeadFrames, Dict]:
    """The frames (to replay the eyes) and what they said then, with masks and any result."""
    d = Path(d)
    frames = load_head_frames(d)
    look = json.loads((d / "look.json").read_text())
    z = np.load(d / "masks.npz")
    H, W = z["_shape"]
    look["masks"] = {k: np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in z.files if k != "_shape"}
    r = d / "result.json"
    look["result"] = json.loads(r.read_text()) if r.exists() else None
    return frames, look


def replay_look(d: Path, tidy: bool = True):
    """(ObjectView, look) of a saved look rebuilt without a segmenter: the scene from its frames, the
    objects from its saved masks (objects.objects_from_masks: the oids and the bin as they were), then
    tidied (eyes/tidy.py) unless `tidy` is False -- to grade the scene and tidy rules on old looks."""
    from roplay.perception.eyes.objects import objects_from_masks
    from roplay.perception.eyes.scene import build_scene
    from roplay.perception.eyes.tidy import tidy as tidy_objects

    frames, look = load_look(d)
    flat = [o["oid"] for o in look["objects"] + look.get("scenery", []) if o.get("flat")]
    ov = objects_from_masks(build_scene(frames), look["masks"], look.get("bin"), flat)
    if tidy:
        ov.tidy_note = tidy_objects(ov)
    return ov, look
