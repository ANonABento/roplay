"""A recorded session -> one LeRobot v3.0 episode (the robot part) + its sidecar on the episode's clock. Offline.

    export(session_dir, out_root, fps=30, task="...")      # writes out_root (a LeRobot v3 dataset of 1 episode)
    finish_parquet(out_root)                               # where pyarrow is (the Mac venv has none: staged first)

Layout written (LeRobot v3.0, as abw_to_lerobot.py's lerobot 0.7 writes it; one chunk, one file):

    data/chunk-000/file-000.parquet           observation.state (21) f32, action (21) f32, observation.gripper_effort (2),
                                              observation.head (head joints), observation.base (3), timestamp,
                                              frame_index, episode_index, index, task_index
    videos/observation.images.<cam>/chunk-000/file-000.mp4     H.264 yuv420p at `fps`
    meta/info.json, meta/stats.json, meta/tasks.parquet, meta/episodes/chunk-000/file-000.parquet
    meta/roplay_session.json                  the session id, the time range, how frames were picked
    sidecar/episode_000000.jsonl              the session's events in the range, `t` = seconds from the episode start

The grid: frame k is at session time t0 + k / fps. observation.state is the sampled state linearly interpolated at it
(the sampler runs at 30-50 Hz on its own clock); action[k] = observation.state[k + 1] (the measured next pose; a live
session has no planner command to record for every joint: the factory recorder's `commanded` is twin-only);
a video frame k is the newest camera frame at or before t0 + k / fps (sample-and-hold; `max_frame_age_s` per camera in
roplay_session.json says how stale the oldest one got). Depth stays in the session (LeRobot video features are 8-bit).
Parquet: written at once when pyarrow is importable, else staged (.npz / .json) and finished by `finish_parquet`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from roplay.recording.reader import SessionReader


def _lerobot21():
    """roplay/factory/episodes/lerobot21.py by path (numpy + stdlib at module level), so this module runs in a bare
    numpy + pyarrow environment too (roplay.factory's package import pulls in pydantic and the rest)."""
    import importlib.util
    import sys

    name = "roplay_lerobot21_by_path"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().parents[1] / "factory" / "episodes" / "lerobot21.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


_L21 = _lerobot21()
image_stats, numeric_stats, read_parquet, write_parquet = (_L21.image_stats, _L21.numeric_stats, _L21.read_parquet,
                                                           _L21.write_parquet)

CODEBASE_VERSION = "v3.0"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_PATH = "meta/episodes/chunk-000/file-000.parquet"
TASKS_PATH = "meta/tasks.parquet"
STAGED = "meta/parquet_pending.json"
CAM_KEYS = {"head": "observation.images.head", "wrist_left": "observation.images.wrist_left",
            "wrist_right": "observation.images.wrist_right"}


def _have_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def _interp(t: np.ndarray, rows: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(grid, t, rows[:, j]) for j in range(rows.shape[1])], 1).astype(np.float32) \
        if rows.shape[1] else np.zeros((len(grid), 0), np.float32)


def _write_video(frames: List[np.ndarray], path: Path, fps: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    if shutil.which("ffmpeg"):
        for codec in (["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"], ["-c:v", "h264_videotoolbox", "-b:v", "4M"]):
            argv = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{w}x{h}", "-r", str(fps), "-i", "-", *codec, "-pix_fmt", "yuv420p", "-g", str(fps), str(path)]
            p = subprocess.run(argv, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames),
                               capture_output=True)
            if p.returncode == 0 and path.is_file() and path.stat().st_size:
                return "h264"
    import cv2

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    return "mp4v"


def _feature(dtype: str, shape: Sequence[int], names=None) -> Dict[str, Any]:
    return {"dtype": dtype, "shape": list(shape), "names": names}


def export(session_dir, out_root, fps: int = 30, task: Optional[str] = None, t_range: Optional[Sequence[float]] = None,
           repo_id: str = "roplay/sessions", parquet: str = "auto") -> Dict[str, Any]:
    """Write `out_root` (must not exist) as a LeRobot v3.0 dataset holding this session as episode 0."""
    s = SessionReader(session_dir)
    out = Path(out_root)
    if out.exists():
        raise FileExistsError(out)
    t, rows, cols = s.state()
    if len(t) < 2:
        raise ValueError(f"{session_dir}: fewer than 2 robot state rows: nothing to export")
    lo, hi = (float(t[0]), float(t[-1])) if t_range is None else (max(float(t_range[0]), float(t[0])),
                                                                  min(float(t_range[1]), float(t[-1])))
    n = int(np.floor((hi - lo) * fps)) + 1
    grid = lo + np.arange(n) / float(fps)
    pick = lambda prefix: [i for i, c in enumerate(cols) if c.startswith(prefix)]  # noqa: E731
    st = _interp(t, rows[:, pick("state.")], grid)
    act = np.concatenate([st[1:], st[-1:]], 0)
    eff = _interp(t, rows[:, pick("effort.")], grid)
    head = _interp(t, rows[:, pick("head.")], grid)
    base = _interp(t, rows[:, pick("base.")], grid)
    fi = np.arange(n, dtype=np.int64)
    table = {"observation.state": st, "action": act, "observation.gripper_effort": eff, "observation.head": head,
             "observation.base": base, "timestamp": (fi / float(fps)).astype(np.float32), "frame_index": fi,
             "episode_index": np.zeros(n, np.int64), "index": fi.copy(), "task_index": np.zeros(n, np.int64)}
    table = {k: v for k, v in table.items() if not (v.ndim == 2 and v.shape[1] == 0)}
    names = {"observation.state": [c[len("state."):] for c in cols if c.startswith("state.")],
             "observation.gripper_effort": [c[len("effort."):] for c in cols if c.startswith("effort.")],
             "observation.head": [c[len("head."):] for c in cols if c.startswith("head.")],
             "observation.base": ["x", "y", "yaw"]}
    names["action"] = names["observation.state"]
    features: Dict[str, Any] = {}
    for k, v in table.items():
        if v.ndim == 2:
            features[k] = _feature("float32", [v.shape[1]], names.get(k))
        else:
            features[k] = _feature("float32" if v.dtype == np.float32 else "int64", [1])
    stats = {k: numeric_stats(v) for k, v in table.items()}
    # videos
    videos: Dict[str, Any] = {}
    for cam in s.cameras():
        info = s.camera_info(cam)
        if info.get("kind") != "color" or not info.get("frames"):
            continue
        ft, frames = s.frames(cam)
        if not frames:
            continue
        k = np.clip(np.searchsorted(ft, grid, side="right") - 1, 0, len(frames) - 1)
        seq = [frames[i] for i in k]
        key = CAM_KEYS.get(cam, f"observation.images.{cam}")
        codec = _write_video(seq, out / VIDEO_PATH.format(video_key=key, chunk_index=0, file_index=0), fps)
        h, w = seq[0].shape[:2]
        features[key] = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                         "info": {"video.height": h, "video.width": w, "video.codec": codec,
                                  "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "video.fps": fps,
                                  "video.channels": 3, "has_audio": False}}
        idx = np.unique(np.linspace(0, n - 1, num=min(50, n)).round().astype(int))
        stats[key] = image_stats(np.stack([seq[i] for i in idx]))
        age = grid - ft[k]
        videos[key] = {"camera": cam, "frames_in_session": len(frames), "max_frame_age_s": float(np.max(age)),
                       "median_frame_age_s": float(np.median(age)), "before_first_frame": int(np.sum(age < 0))}
    task = task or _task(s) or f"{s.meta.get('scenario') or 'session'} session"
    info = {"codebase_version": CODEBASE_VERSION, "robot_type": "agibot_g2", "total_episodes": 1, "total_frames": n,
            "total_tasks": 1, "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 500,
            "fps": fps, "splits": {"train": "0:1"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH,
            "features": features}
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    (out / "meta/stats.json").write_text(json.dumps(stats))
    episode = {"episode_index": 0, "tasks": [task], "length": n, "data/chunk_index": 0, "data/file_index": 0,
               "dataset_from_index": 0, "dataset_to_index": n, "meta/episodes/chunk_index": 0,
               "meta/episodes/file_index": 0}
    for key in videos:
        episode.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0,
                        f"videos/{key}/from_timestamp": 0.0, f"videos/{key}/to_timestamp": n / float(fps)})
    for k, v in stats.items():
        if k in table:
            for stat, val in v.items():
                episode[f"stats/{k}/{stat}"] = val
    src = {"format": "roplay_session/1 -> lerobot v3.0", "session": s.meta.get("id"), "session_dir": str(s.dir),
           "t_range": [lo, hi], "fps": fps, "repo_id": repo_id, "action": "observation.state[k + 1] (measured)",
           "videos": videos, "labels": s.labels, "models": s.meta.get("models"), "persona": s.meta.get("persona")}
    (out / "meta/roplay_session.json").write_text(json.dumps(src, indent=1, default=str))
    side = out / "sidecar" / "episode_000000.jsonl"
    side.parent.mkdir(parents=True, exist_ok=True)
    with open(side, "w", encoding="utf-8") as f:
        for e in s.events():
            if lo - 1e-9 <= e.get("t", 0.0) <= hi + 1e-9:
                f.write(json.dumps({**e, "t": round(e["t"] - lo, 6), "t_session": e["t"]}, ensure_ascii=False) + "\n")
    if (s.dir / "brain").is_dir():  # the blobs the sidecar's requests point at
        shutil.copytree(s.dir / "brain", out / "sidecar" / "brain")
    want = parquet == "require" or (parquet == "auto" and _have_pyarrow())
    _stage(out, table, episode, task)
    if want:
        finish_parquet(out)
    return {"out": str(out), "frames": n, "fps": fps, "t_range": [lo, hi], "videos": videos, "task": task,
            "parquet": "written" if want else "staged (run finish_parquet where pyarrow is)"}


def _task(s: SessionReader) -> Optional[str]:
    finals = [e.get("text") for e in s.events("stt.final") if e.get("text")]
    if finals:
        return finals[0]
    turns = [e.get("text") for e in s.events("brain.turn") if e.get("phase") == "start" and e.get("text")]
    return turns[0] if turns else None


def _stage(out: Path, table: Dict[str, np.ndarray], episode: Dict[str, Any], task: str) -> None:
    d = out / DATA_PATH.format(chunk_index=0, file_index=0)
    d.parent.mkdir(parents=True, exist_ok=True)
    np.savez(d.with_suffix(".npz"), **table)
    e = out / EPISODES_PATH
    e.parent.mkdir(parents=True, exist_ok=True)
    e.with_suffix(".json").write_text(json.dumps([episode]))
    (out / "meta/tasks.json").write_text(json.dumps([{"task_index": 0, "task": task}]))
    (out / STAGED).write_text(json.dumps({"staged": True}))


def finish_parquet(root) -> Dict[str, Any]:
    """Staged tables -> the three parquet files (needs pyarrow)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    d = root / DATA_PATH.format(chunk_index=0, file_index=0)
    with np.load(d.with_suffix(".npz")) as z:
        cols = {k: z[k] for k in z.files}
    write_parquet(cols, d)
    eps = json.loads((root / EPISODES_PATH).with_suffix(".json").read_text())
    keys = list(eps[0].keys())
    arrays = []
    for k in keys:
        vals = [e[k] for e in eps]
        arrays.append(pa.array(vals))
    pq.write_table(pa.Table.from_arrays(arrays, names=keys), root / EPISODES_PATH)
    tasks = json.loads((root / "meta/tasks.json").read_text())
    try:  # LeRobot reads tasks.parquet with pandas: the task text is the frame's index
        import pandas as pd

        pd.DataFrame({"task_index": [t["task_index"] for t in tasks]},
                     index=pd.Index([t["task"] for t in tasks], name="task")).to_parquet(root / TASKS_PATH)
    except ImportError:
        meta = {"index_columns": ["task"], "column_indexes": [], "columns": [
            {"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64",
             "metadata": None},
            {"name": "task", "field_name": "task", "pandas_type": "unicode", "numpy_type": "object", "metadata": None}],
            "creator": {"library": "pyarrow", "version": pa.__version__}, "pandas_version": "2.2.0"}
        t = pa.table({"task_index": pa.array([x["task_index"] for x in tasks], pa.int64()),
                      "task": pa.array([x["task"] for x in tasks], pa.string())})
        pq.write_table(t.replace_schema_metadata({b"pandas": json.dumps(meta).encode()}), root / TASKS_PATH)
    for p in (d.with_suffix(".npz"), (root / EPISODES_PATH).with_suffix(".json"), root / "meta/tasks.json",
              root / STAGED):
        try:
            p.unlink()
        except OSError:
            pass
    return {"written": 3}


def read_episode(root, episode: int = 0) -> Dict[str, Any]:
    """One episode back: {info, table (numpy columns), episode (its row), task, videos {key: path}, sidecar [..]}.
    Reads the parquet files (pyarrow) or, when only staged, the staged tables."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != CODEBASE_VERSION:
        raise ValueError(f"not LeRobot {CODEBASE_VERSION}: {info.get('codebase_version')}")
    d = root / DATA_PATH.format(chunk_index=0, file_index=0)
    if d.is_file():
        table = read_parquet(d)
        import pyarrow.parquet as pq

        eps = pq.read_table(root / EPISODES_PATH).to_pylist()
        tasks = pq.read_table(root / TASKS_PATH).to_pydict()
        task_text = tasks.get("task", [None])
    else:
        with np.load(d.with_suffix(".npz")) as z:
            table = {k: z[k] for k in z.files}
        eps = json.loads((root / EPISODES_PATH).with_suffix(".json").read_text())
        task_text = [t["task"] for t in json.loads((root / "meta/tasks.json").read_text())]
    ep = next(e for e in eps if e["episode_index"] == episode)
    sel = (table["index"] >= ep["dataset_from_index"]) & (table["index"] < ep["dataset_to_index"])
    table = {k: v[sel] for k, v in table.items()}
    vids = {k: root / VIDEO_PATH.format(video_key=k, chunk_index=ep[f"videos/{k}/chunk_index"],
                                        file_index=ep[f"videos/{k}/file_index"])
            for k, f in info["features"].items() if f.get("dtype") == "video"}
    side = root / "sidecar" / f"episode_{episode:06d}.jsonl"
    sidecar = [json.loads(x) for x in side.read_text(encoding="utf-8").splitlines() if x.strip()] if side.is_file() else []
    return {"info": info, "table": table, "episode": ep, "task": ep["tasks"][0] if ep.get("tasks") else task_text[0],
            "videos": vids, "sidecar": sidecar}
