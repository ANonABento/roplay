"""The on-disk episode format ("roplay_episodes/1"): LeRobot v3's feature names, files lerobot needn't read.

Why not LeRobot v3 itself: the Mac's venv has no `lerobot` (nor pyarrow / pandas / av), and network
installs are off-limits here. So this writes a plain format with the SAME feature names, shapes, dtypes and
image sizes as `scripts/learn/abw_to_lerobot.py` writes for AgiBot World, and
`scripts/factory/episodes_to_lerobot.py` turns it into a LeRobot v3 dataset in a venv that has lerobot
(the 5090's; untested here).

    <root>/
        meta/info.json             format, fps, robot_type, features {key: dtype, shape, names}, counts, config
        meta/episodes.jsonl        one line per episode: index, length, task, item, kind, seed, ok, label,
                                   receipt (the episode's final Receipt), timings, file digests
        meta/tasks.jsonl           task_index, task
        data/episode_000000.npz    every per-frame array but the colour images (np.savez_compressed):
                                   timestamp, frame_index, observation.state, observation.commanded, action,
                                   observation.head_joints, observation.gripper_effort, privileged.item_pose,
                                   stage_index, observation.images.head_depth (uint16 mm), stage_names
        videos/observation.images.<cam>/episode_000000.mp4   colour images, H.264 (cv2 'avc1'; LeRobot's
                                   own video layout), lossy: CRF is OpenCV's default

    from roplay.factory.episodes.dataset import EpisodeDataset
    ds = EpisodeDataset("…/04_teacher/dataset")
    ds.episodes[0]["receipt"]["status"]; ep = ds.load(0)       # {key: array (T, ...)}, images decoded RGB
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from roplay.factory.episodes.adapter import G2_NAMES
from roplay.factory.episodes.recorder import COLOR_CAMS, DEPTH_CAMS

FORMAT = "roplay_episodes/1"
ROBOT_TYPE = "agibot_g2"  # as abw_to_lerobot.py
HEAD = ["head_joint1", "head_joint2", "head_joint3"]

FEATURES: Dict[str, Dict[str, Any]] = {
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "frame_index": {"dtype": "int64", "shape": [1], "names": None},
    "observation.state": {"dtype": "float32", "shape": [21], "names": list(G2_NAMES)},
    "action": {"dtype": "float32", "shape": [21], "names": list(G2_NAMES)},
    "observation.commanded": {"dtype": "float32", "shape": [21], "names": list(G2_NAMES)},
    "observation.head_joints": {"dtype": "float32", "shape": [3], "names": HEAD},
    "observation.gripper_effort": {"dtype": "float32", "shape": [2], "names": ["left_gripper", "right_gripper"]},
    "privileged.item_pose": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
    "stage_index": {"dtype": "int16", "shape": [1], "names": None},
}
for _k, (_cam, (_h, _w)) in COLOR_CAMS.items():
    FEATURES[_k] = {"dtype": "video", "shape": [_h, _w, 3], "names": ["height", "width", "channels"], "camera": _cam}
for _k, (_cam, (_h, _w)) in DEPTH_CAMS.items():
    FEATURES[_k] = {"dtype": "uint16", "shape": [_h, _w], "names": ["height", "width"], "camera": _cam,
                    "unit": "mm, 0 = no reading"}
# the features an AgiBot World shard has too (abw_to_lerobot.py): keep only these to mix the two
SHARED_WITH_ABW = ("observation.state", "action") + tuple(COLOR_CAMS)


def _sha(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _write_mp4(path: Path, frames: np.ndarray, fps: float) -> str:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    T, h, w = frames.shape[:3]
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), float(fps), (w, h))
        if vw.isOpened():
            for f in frames:
                vw.write(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR))
            vw.release()
            return codec
    raise RuntimeError(f"OpenCV can't write {path} (no avc1 / mp4v)")


def read_mp4(path: Path) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(out) if out else np.zeros((0,), np.uint8)


class EpisodeWriter:
    """Appends episodes to a dataset folder. `config`: what made the episodes (fps, cameras, teacher options);
    reopening a folder whose info.json has the same config keeps its episodes (a resumed run), a different
    config is refused unless `fresh` (then the folder is emptied)."""

    def __init__(self, root: str | Path, fps: float, config: Optional[Mapping[str, Any]] = None,
                 fresh: bool = False):
        self.root = Path(root)
        self.fps = float(fps)
        self.config = dict(config or {})
        info = self.root / "meta" / "info.json"
        if info.is_file() and not fresh:
            old = json.loads(info.read_text())
            if old.get("config") != json.loads(json.dumps(self.config, default=str)) or old.get("fps") != self.fps:
                raise ValueError(f"{self.root} holds episodes made with another config; pass fresh=True to replace them")
        elif self.root.exists() and fresh:
            shutil.rmtree(self.root)
        (self.root / "meta").mkdir(parents=True, exist_ok=True)
        (self.root / "data").mkdir(exist_ok=True)
        self.episodes: List[Dict[str, Any]] = _read_jsonl(self.root / "meta" / "episodes.jsonl")
        self.tasks: List[str] = [t["task"] for t in _read_jsonl(self.root / "meta" / "tasks.jsonl")]
        # image key -> per-frame shape, as recorded (the recorder's image_size may differ from FEATURES' defaults)
        self.image_shapes: Dict[str, List[int]] = {}
        if self.episodes and info.is_file():
            for k, f in json.loads(info.read_text()).get("features", {}).items():
                if k in COLOR_CAMS or k in DEPTH_CAMS:
                    self.image_shapes[k] = list(f["shape"])
        self._write_info()

    def done(self) -> Dict[tuple, Dict[str, Any]]:
        """(seed, item) -> the episode already written (to skip it on a resumed run)."""
        return {(e.get("seed"), e.get("item")): e for e in self.episodes}

    def add(self, arrays: Mapping[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
        """Write one episode (arrays as EpisodeRecorder.arrays() makes them) and its meta (task, item, seed,
        receipt, ...). Returns its episodes.jsonl line."""
        i = len(self.episodes)
        T = int(len(arrays["timestamp"]))
        for k, v in arrays.items():
            if k != "stage_names" and hasattr(v, "shape") and v.ndim and len(v) != T and v.size:
                raise ValueError(f"{k}: {len(v)} frames, timestamp has {T}")
        shapes = {k: list(np.asarray(arrays[k]).shape[1:]) for k in (*COLOR_CAMS, *DEPTH_CAMS)
                  if k in arrays and np.asarray(arrays[k]).size}
        for k, sh in shapes.items():
            if k in self.image_shapes and self.image_shapes[k] != sh:
                raise ValueError(f"{k}: {sh}, the dataset's earlier episodes have {self.image_shapes[k]}")
        self.image_shapes.update(shapes)
        task = str(meta["task"])
        if task not in self.tasks:
            self.tasks.append(task)
            with (self.root / "meta" / "tasks.jsonl").open("a") as f:
                f.write(json.dumps({"task_index": self.tasks.index(task), "task": task}) + "\n")
        files: Dict[str, str] = {}
        npz = {k: np.asarray(v) for k, v in arrays.items() if k not in COLOR_CAMS and k != "stage_names"
               and not (k in DEPTH_CAMS and not np.asarray(v).size)}
        npz["stage_names"] = np.asarray(arrays.get("stage_names", []), dtype=str)
        p = self.root / "data" / f"episode_{i:06d}.npz"
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, **npz)
        os.replace(tmp, p)
        files[str(p.relative_to(self.root))] = _sha(p)
        codec = None
        for k in COLOR_CAMS:
            v = arrays.get(k)
            if v is None or not np.asarray(v).size:
                continue
            vp = self.root / "videos" / k / f"episode_{i:06d}.mp4"
            codec = _write_mp4(vp, np.asarray(v), self.fps)
            files[str(vp.relative_to(self.root))] = _sha(vp)
        line = {"episode_index": i, "length": T, "task_index": self.tasks.index(task), **dict(meta),
                "video_codec": codec, "files": files,
                "bytes": sum((self.root / f).stat().st_size for f in files)}
        line = json.loads(json.dumps(line, default=str))
        with (self.root / "meta" / "episodes.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        self.episodes.append(line)
        self._write_info()
        return line

    def _write_info(self) -> None:
        cams = any((self.root / "videos").glob("*/*.mp4")) if (self.root / "videos").exists() else False
        feats = {k: dict(v) for k, v in FEATURES.items() if cams or (k not in COLOR_CAMS and k not in DEPTH_CAMS)}
        for k, sh in self.image_shapes.items():
            if k in feats:
                feats[k]["shape"] = list(sh)
        info = {"format": FORMAT, "like": "LeRobot v3 feature names (convert: scripts/factory/episodes_to_lerobot.py)",
                "robot_type": ROBOT_TYPE, "fps": self.fps, "features": feats,
                "action_meaning": "action[k] = observation.commanded[k+1]: absolute joint targets (rad) and "
                                  "grippers 0 open .. 1 closed one step (1/fps) ahead (G2Adapter)",
                "shared_with_agibot_world": list(SHARED_WITH_ABW),
                "total_episodes": len(self.episodes), "total_frames": sum(e["length"] for e in self.episodes),
                "total_tasks": len(self.tasks), "ok_episodes": sum(bool(e.get("ok")) for e in self.episodes),
                "bytes": sum(e.get("bytes", 0) for e in self.episodes),
                "config": json.loads(json.dumps(self.config, default=str))}
        p = self.root / "meta" / "info.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=1))
        tmp.replace(p)


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a torn last line from a killed run
            continue
    return out


class EpisodeDataset:
    """Read a dataset folder back."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.info: Dict[str, Any] = json.loads((self.root / "meta" / "info.json").read_text())
        if self.info.get("format") != FORMAT:
            raise ValueError(f"{self.root}: format {self.info.get('format')!r}, expected {FORMAT!r}")
        self.episodes = _read_jsonl(self.root / "meta" / "episodes.jsonl")
        self.tasks = [t["task"] for t in _read_jsonl(self.root / "meta" / "tasks.jsonl")]

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    def __len__(self) -> int:
        return len(self.episodes)

    def load(self, i: int, images: bool = True) -> Dict[str, Any]:
        """Episode i's arrays (frame axis first), `stage_names`, `task`; images: decode the videos (else the
        colour images and the depth are left out)."""
        e = self.episodes[i]
        with np.load(self.root / "data" / f"episode_{i:06d}.npz") as z:
            out: Dict[str, Any] = {k: z[k] for k in z.files}
        out["stage_names"] = [str(s) for s in out.get("stage_names", [])]
        if images:
            for k in COLOR_CAMS:
                vp = self.root / "videos" / k / f"episode_{i:06d}.mp4"
                if vp.is_file():
                    out[k] = read_mp4(vp)
        else:
            for k in DEPTH_CAMS:
                out.pop(k, None)
        out["task"] = self.tasks[e["task_index"]]
        return out
