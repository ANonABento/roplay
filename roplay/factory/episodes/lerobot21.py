"""roplay_episodes/1 -> LeRobot v2.1 (the layout RLDX-1.1 fine-tunes on), and the checks of such a dataset.

    <out>/
        data/chunk-000/episode_000000.parquet      observation.state (21) f32, action (21) f32, timestamp f32,
                                                    frame_index, episode_index, index, task_index (int64)
        videos/chunk-000/observation.images.<cam>/episode_000000.mp4     H.264 yuv420p, one per camera
        meta/info.json            codebase_version v2.1, fps, data_path / video_path, counts, features
        meta/episodes.jsonl       episode_index, tasks, length
        meta/tasks.jsonl          task_index, task
        meta/episodes_stats.jsonl per episode: {feature: min, max, mean, std, q01, q99, count}
        meta/stats.json           the same over the whole dataset (RLDX normalises with q01 / q99)
        meta/modality.json        state / action groups (left_arm 0-7, right_arm 7-14, grippers 14-16, waist 16-21),
                                  video short names, annotation.human.task_description <- task_index
        meta/roplay_source.json   where each episode came from (source index, seed, item, labels), the options

Kept: successful episodes only (default; `success` = "teacher": the teacher's own `ok`, the stricter one with the
clearance gate and home; "state": `judge.ok` from episodes/check.py, the factory gate's check; "both": both).
Held out: whole table seeds (`holdout_seeds`, or a `holdout_frac` of the seeds drawn with `split_seed`) go to a
second dataset `<out>_heldout`, never to the training one. Depth is always dropped (RLDX-1.1-PT-IMG takes RGB;
LeRobot video features are 8-bit). Videos are copied when they already have the wanted size and are H.264,
else decoded, fitted (recorder.fit_image: squash | crop) and re-encoded (ffmpeg libx264 if on PATH, else OpenCV).
`timestamp` is the nominal frame_index / fps (LeRobot checks the spacing to 1e-4 s; at 30 Hz the recorder's
true sample times are up to 1 ms off it, kept in roplay_source.json as `max_timestamp_jitter_s`).

Parquet needs pyarrow, which this Mac's venv does not have. `parquet="stage"` writes everything else and the
exact parquet columns as `data/chunk-000/episode_000000.npz`; `finish_parquet(out)` (numpy + pyarrow only:
this file imports nothing else at module level, so the laptop can load it by path) turns them into parquet.

This module is loaded by path in scripts/factory/{episodes_to_lerobot21,check_lerobot21}.py: keep its
module-level imports to the standard library and numpy.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

CODEBASE_VERSION = "v2.1"
CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
SOURCE_FORMAT = "roplay_episodes/1"
DIM = 21
# the 21-d G2 vector's groups (adapter.py: ARM_SLICE / GRIP_SLICE / WAIST_SLICE), named as RLDX's modality.json wants
GROUPS: Dict[str, Tuple[int, int]] = {"left_arm": (0, 7), "right_arm": (7, 14), "grippers": (14, 16), "waist": (16, 21)}
VIDEO_KEYS: Dict[str, str] = {"head": "observation.images.head", "wrist_left": "observation.images.wrist_left",
                              "wrist_right": "observation.images.wrist_right"}
DEFAULT_IMAGE_SIZE = (192, 320)  # h, w: <= 65,536 px and multiples of 32, so RLDX-1.1 keeps it as is
RLDX_MAX_AREA, RLDX_MULTIPLE = 65536, 32
SUCCESS_LABELS = ("teacher", "state", "both")
INT_COLS = ("frame_index", "episode_index", "index", "task_index")
STAGED_MARKER = "meta/parquet_pending.json"
IMAGE_STATS_FRAMES = 50  # frames per episode and camera sampled for the image stats (LeRobot samples too)


class ParquetUnavailable(ImportError):
    pass


# --- small helpers ----------------------------------------------------------------------------------------------
def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not Path(p).is_file():
        return []
    out = []
    for line in Path(p).read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a torn last line from a killed run
                continue
    return out


def write_jsonl(p: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    Path(p).write_text("".join(json.dumps(r) + "\n" for r in rows))


def rldx_fits(h: int, w: int) -> bool:
    """RLDX-1.1 keeps a view as is when its area is <= 65,536 px and both sides are multiples of 32."""
    return h * w <= RLDX_MAX_AREA and h % RLDX_MULTIPLE == 0 and w % RLDX_MULTIPLE == 0


def parse_seeds(text: Optional[str]) -> Set[int]:
    """'1000-1029,5,7' -> {5, 7, 1000, ..., 1029}."""
    out: Set[int] = set()
    for part in str(text or "").replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def success_of(e: Mapping[str, Any], label: str = "teacher") -> Tuple[bool, str]:
    """(kept?, why not) of a source episode under a success label."""
    if label not in SUCCESS_LABELS:
        raise ValueError(f"success {label!r}: one of {SUCCESS_LABELS}")
    teacher = bool(e.get("ok"))
    j = e.get("judge")
    state = bool(j.get("ok")) if isinstance(j, Mapping) else None
    if label == "teacher":
        return teacher, "" if teacher else f"teacher failed ({e.get('label', '?')})"
    if state is None:
        return False, "no state check recorded (judge)"
    if label == "state":
        return state, "" if state else f"state check failed ({j.get('why', '?')})"
    ok = teacher and state
    return ok, "" if ok else "; ".join(([f"teacher failed ({e.get('label', '?')})"] if not teacher else [])
                                       + ([f"state check failed ({j.get('why', '?')})"] if not state else []))


def split_by_seed(episodes: Sequence[Mapping[str, Any]], holdout_seeds: Optional[Iterable[int]] = None,
                  holdout_frac: float = 0.0, split_seed: int = 0) -> Tuple[List[int], List[int], List[int]]:
    """Source episode indices -> (train, heldout, the held-out seeds). Whole seeds (tables) go one way: a held-out
    table is never seen in training. holdout_frac: that share of the distinct seeds (at least one when > 0), drawn
    with numpy's default_rng(split_seed); explicit holdout_seeds are added to it."""
    seeds = sorted({int(e["seed"]) for e in episodes})
    held = set(int(s) for s in (holdout_seeds or ()))
    if holdout_frac > 0 and seeds:
        n = max(1, int(round(holdout_frac * len(seeds))))
        held |= set(int(s) for s in np.random.default_rng(split_seed).choice(seeds, size=min(n, len(seeds)), replace=False))
    train = [i for i, e in enumerate(episodes) if int(e["seed"]) not in held]
    heldout = [i for i, e in enumerate(episodes) if int(e["seed"]) in held]
    return train, heldout, sorted(held)


# --- stats ------------------------------------------------------------------------------------------------------
def numeric_stats(x: np.ndarray) -> Dict[str, Any]:
    """Per-dimension min, max, mean, std (population), q01, q99 and the frame count of (N,) or (N, D) data."""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
            "q01": np.quantile(x, 0.01, axis=0).tolist(), "q99": np.quantile(x, 0.99, axis=0).tolist(),
            "count": [int(len(x))]}


def image_stats(frames: np.ndarray) -> Dict[str, Any]:
    """Per-channel stats of (N, h, w, 3) uint8 frames in [0, 1], shaped (3, 1, 1) as LeRobot v2.1 writes them."""
    x = np.asarray(frames, np.float32).reshape(-1, 3) / 255.0
    sh = lambda v: [[[float(c)]] for c in v]  # noqa: E731
    return {"min": sh(x.min(0)), "max": sh(x.max(0)), "mean": sh(x.mean(0)), "std": sh(x.std(0)),
            "q01": sh(np.quantile(x, 0.01, axis=0)), "q99": sh(np.quantile(x, 0.99, axis=0)),
            "count": [int(len(frames))]}


def aggregate_image_stats(per_ep: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Whole-dataset image stats from per-episode ones: exact min / max / mean / std (pooled variance); q01 / q99
    are the count-weighted mean of the episodes' (an approximation; RLDX does not normalise images with them)."""
    n = np.asarray([s["count"][0] for s in per_ep], np.float64)
    g = lambda k: np.asarray([np.asarray(s[k], np.float64).reshape(3) for s in per_ep])  # noqa: E731
    w = n / n.sum()
    mean = (w[:, None] * g("mean")).sum(0)
    var = (w[:, None] * (g("std") ** 2 + (g("mean") - mean) ** 2)).sum(0)
    sh = lambda v: [[[float(c)]] for c in v]  # noqa: E731
    return {"min": sh(g("min").min(0)), "max": sh(g("max").max(0)), "mean": sh(mean), "std": sh(np.sqrt(var)),
            "q01": sh((w[:, None] * g("q01")).sum(0)), "q99": sh((w[:, None] * g("q99")).sum(0)),
            "count": [int(n.sum())]}


def sample_indices(T: int, n: int = IMAGE_STATS_FRAMES) -> np.ndarray:
    return np.unique(np.linspace(0, max(T - 1, 0), num=min(n, T)).round().astype(int)) if T else np.zeros(0, int)


# --- the per-episode table ---------------------------------------------------------------------------------------
def episode_table(ep: Mapping[str, np.ndarray], episode_index: int, index0: int, task_index: int,
                  fps: float) -> Dict[str, np.ndarray]:
    """The parquet columns of one episode from a roplay_episodes/1 episode's arrays (frame axis first).
    timestamp = frame_index / fps (nominal); index runs over the whole dataset from index0."""
    S = np.asarray(ep["observation.state"], np.float32)
    A = np.asarray(ep["action"], np.float32)
    T = len(S)
    if S.shape != (T, DIM) or A.shape != (T, DIM):
        raise ValueError(f"episode {episode_index}: state {S.shape}, action {A.shape}; want ({T}, {DIM})")
    fi = np.arange(T, dtype=np.int64)
    return {"observation.state": S, "action": A, "timestamp": (fi / float(fps)).astype(np.float32),
            "frame_index": fi, "episode_index": np.full(T, episode_index, np.int64),
            "index": index0 + fi, "task_index": np.full(T, task_index, np.int64)}


def write_parquet(cols: Mapping[str, np.ndarray], path: Path) -> None:
    """One episode's columns -> parquet: (T, D) arrays as fixed_size_list<float32>[D] (what LeRobot's HF datasets
    write for a Sequence of known length; pandas reads it as arrays per row), (T,) as plain columns."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ParquetUnavailable(
            "pyarrow is not installed here, so parquet cannot be written. Either run the conversion where pyarrow is "
            "(the training laptop's venv), or convert with parquet='stage' (--parquet stage) and run "
            "`python scripts/factory/episodes_to_lerobot21.py --finish-parquet <out>` there.") from e
    arrays, names = [], []
    for k, v in cols.items():
        v = np.asarray(v)
        if v.ndim == 2:
            arr = pa.FixedSizeListArray.from_arrays(pa.array(np.ascontiguousarray(v).reshape(-1)), int(v.shape[1]))
        elif v.ndim == 1:
            arr = pa.array(v)
        else:
            raise ValueError(f"{k}: {v.shape}, only (T,) and (T, D) columns")
        arrays.append(arr)
        names.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.parquet")
    pq.write_table(pa.Table.from_arrays(arrays, names=names), tmp)
    os.replace(tmp, path)


def read_parquet(path: Path) -> Dict[str, np.ndarray]:
    """A parquet episode back as numpy columns (pyarrow needed)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ParquetUnavailable("pyarrow is not installed here") from e
    t = pq.read_table(path)
    out = {}
    for name in t.column_names:
        col = t.column(name).combine_chunks()
        if hasattr(col.type, "list_size"):
            out[name] = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), col.type.list_size)
        else:
            out[name] = col.to_numpy(zero_copy_only=False)
    return out


def finish_parquet(root: str | Path, keep_staged: bool = False) -> Dict[str, Any]:
    """Staged episode tables (data/chunk-*/episode_*.npz, from parquet='stage') -> parquet next to them.
    Needs numpy + pyarrow only. Returns {"written": n}."""
    root = Path(root)
    staged = sorted(root.glob("data/chunk-*/episode_*.npz"))
    for p in staged:
        with np.load(p) as z:
            cols = {k: z[k] for k in z.files}
        order = ["observation.state", "action", "timestamp", *INT_COLS]
        write_parquet({k: cols[k] for k in order if k in cols}, p.with_suffix(".parquet"))
        if not keep_staged:
            p.unlink()
    marker = root / STAGED_MARKER
    if marker.is_file() and not keep_staged:
        marker.unlink()
    return {"written": len(staged)}


# --- videos -----------------------------------------------------------------------------------------------------
def probe_video(path: Path) -> Dict[str, Any]:
    """{frames (decoded), height, width, fourcc} of an mp4, through OpenCV (counts by decoding: the container's
    frame count can be wrong)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"frames": 0, "height": 0, "width": 0, "fourcc": ""}
    fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return {"frames": n, "height": h, "width": w, "fourcc": "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4))}


def read_video(path: Path) -> np.ndarray:
    """(T, h, w, 3) uint8 RGB."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(out) if out else np.zeros((0, 0, 0, 3), np.uint8)


def encode_video(frames: np.ndarray, path: Path, fps: float, crf: int = 18, gop: int = 2) -> str:
    """(T, h, w, 3) uint8 RGB -> H.264 yuv420p mp4 at `fps` (frame k at k / fps). ffmpeg + libx264 when on PATH
    (gop: keyframe every `gop` frames, LeRobot's own default 2, for fast random access), else OpenCV's avc1
    writer (its own keyframe interval). Returns the encoder used."""
    path.parent.mkdir(parents=True, exist_ok=True)
    T, h, w = frames.shape[:3]
    if h % 2 or w % 2:
        raise ValueError(f"{path.name}: {w}x{h}; yuv420p needs even sides")
    ff = shutil.which("ffmpeg")
    if ff:
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(int(crf)),
               "-g", str(int(gop)), "-preset", "medium", "-an", "-movflags", "+faststart", str(path)]
        p = subprocess.run(cmd, input=np.ascontiguousarray(frames, np.uint8).tobytes(), capture_output=True)
        if p.returncode == 0:
            return "ffmpeg-libx264"
        err = p.stderr.decode(errors="replace")[-300:]
        if "libx264" not in err:
            raise RuntimeError(f"ffmpeg failed on {path}: {err}")
    import cv2

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), float(fps), (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"no H.264 encoder for {path} (no ffmpeg with libx264, OpenCV has no avc1)")
    for f in frames:
        vw.write(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR))
    vw.release()
    return "opencv-avc1"


# --- meta -------------------------------------------------------------------------------------------------------
def modality_json(video_keys: Sequence[str] = tuple(VIDEO_KEYS.values())) -> Dict[str, Any]:
    """meta/modality.json: the 21-d state / action groups, the video short names, the language annotation.
    (The `{"original_key": ...}` shape of the video entries is GR00T's LeRobot convention, which RLDX's
    modality.json follows as far as known: UNVERIFIED against RLDX's loader.)"""
    groups = {g: {"start": a, "end": b} for g, (a, b) in GROUPS.items()}
    short = {v: k for k, v in VIDEO_KEYS.items()}
    return {"state": json.loads(json.dumps(groups)), "action": json.loads(json.dumps(groups)),
            "video": {short.get(k, k.split(".")[-1]): {"original_key": k} for k in video_keys},
            "annotation": {"human.task_description": {"original_key": "task_index"}}}


def info_json(*, fps: float, robot_type: str, names: Sequence[str], image_hw: Mapping[str, Tuple[int, int]],
              episodes: int, frames: int, tasks: int, codec: str = "h264") -> Dict[str, Any]:
    feats: Dict[str, Any] = {}
    for k, (h, w) in image_hw.items():
        feats[k] = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                    "info": {"video.height": h, "video.width": w, "video.codec": codec, "video.pix_fmt": "yuv420p",
                             "video.is_depth_map": False, "video.fps": int(round(fps)), "video.channels": 3,
                             "has_audio": False}}
    feats["observation.state"] = {"dtype": "float32", "shape": [DIM], "names": list(names)}
    feats["action"] = {"dtype": "float32", "shape": [DIM], "names": list(names)}
    feats["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    for k in INT_COLS:
        feats[k] = {"dtype": "int64", "shape": [1], "names": None}
    return {"codebase_version": CODEBASE_VERSION, "robot_type": robot_type, "total_episodes": episodes,
            "total_frames": frames, "total_tasks": tasks, "total_videos": episodes * len(image_hw),
            "total_chunks": max(1, math.ceil(episodes / CHUNKS_SIZE)) if episodes else 0, "chunks_size": CHUNKS_SIZE,
            "fps": int(round(fps)), "splits": {"train": f"0:{episodes}"}, "data_path": DATA_PATH,
            "video_path": VIDEO_PATH, "features": feats}


# --- the source -------------------------------------------------------------------------------------------------
class Source:
    """A roplay_episodes/1 dataset, read without importing roplay (dataset.py's EpisodeDataset needs the robot
    profile packages; this needs numpy + cv2 only)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        if self.info.get("format") != SOURCE_FORMAT:
            raise ValueError(f"{self.root}: format {self.info.get('format')!r}, expected {SOURCE_FORMAT!r}")
        self.episodes = read_jsonl(self.root / "meta" / "episodes.jsonl")
        self.tasks = [t["task"] for t in sorted(read_jsonl(self.root / "meta" / "tasks.jsonl"),
                                                key=lambda t: t["task_index"])]
        self.fps = float(self.info["fps"])
        self.names = list(self.info["features"]["observation.state"]["names"])
        if len(self.names) != DIM:
            raise ValueError(f"{self.root}: observation.state has {len(self.names)} names, expected {DIM}")

    def arrays(self, i: int) -> Dict[str, np.ndarray]:
        with np.load(self.root / "data" / f"episode_{i:06d}.npz") as z:
            return {k: z[k] for k in z.files if k != "observation.images.head_depth"}

    def video(self, i: int, key: str) -> Path:
        return self.root / "videos" / key / f"episode_{i:06d}.mp4"


# --- the conversion ---------------------------------------------------------------------------------------------
def _write_dataset(src: Source, out: Path, picks: Sequence[int], *, image_size, image_fit: str, video: str,
                   parquet: str, crf: int, gop: int, extra: Mapping[str, Any]) -> Dict[str, Any]:
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)
    tasks: List[str] = []
    ep_rows, ep_stats, sources = [], [], []
    num: Dict[str, List[np.ndarray]] = {"observation.state": [], "action": [], "timestamp": [],
                                        **{k: [] for k in INT_COLS}}
    img_eps: Dict[str, List[Dict[str, Any]]] = {k: [] for k in VIDEO_KEYS.values()}
    target = {k: tuple(image_size) if image_size else None for k in VIDEO_KEYS.values()}
    image_hw: Dict[str, Tuple[int, int]] = {}
    index0, copied, encoded, encoders = 0, 0, 0, set()
    jitter = 0.0
    for new_i, i in enumerate(picks):
        e = src.episodes[i]
        a = src.arrays(i)
        T = int(e["length"])
        if len(a["observation.state"]) != T:
            raise ValueError(f"source episode {i}: {len(a['observation.state'])} frames, episodes.jsonl says {T}")
        task = src.tasks[int(e["task_index"])]
        if task not in tasks:
            tasks.append(task)
        ti = tasks.index(task)
        cols = episode_table(a, new_i, index0, ti, src.fps)
        if "timestamp" in a and T:
            jitter = max(jitter, float(np.abs(np.asarray(a["timestamp"], np.float64) - np.arange(T) / src.fps).max()))
        chunk = new_i // CHUNKS_SIZE
        dp = out / DATA_PATH.format(episode_chunk=chunk, episode_index=new_i)
        dp.parent.mkdir(parents=True, exist_ok=True)
        if parquet == "stage":
            np.savez(dp.with_suffix(".npz"), **cols)
        else:
            write_parquet(cols, dp)
        st = {k: numeric_stats(v) for k, v in cols.items()}
        for k, v in cols.items():
            num[k].append(v)
        # videos
        for key in VIDEO_KEYS.values():
            sp = src.video(i, key)
            if not sp.is_file():
                raise FileNotFoundError(f"{sp}: the source has no {key} video (recorded without cameras?); a camera "
                                        "policy can't be trained on it")
            vp = out / VIDEO_PATH.format(episode_chunk=chunk, video_key=key, episode_index=new_i)
            vp.parent.mkdir(parents=True, exist_ok=True)
            pr = probe_video(sp)
            want = target[key] or (pr["height"], pr["width"])
            fits = (pr["height"], pr["width"]) == tuple(want) and pr["fourcc"].lower() in ("avc1", "h264") \
                and pr["frames"] == T
            frames = None
            if video == "copy" or (video == "auto" and fits):
                if not fits:
                    raise ValueError(f"{sp}: {pr} can't be copied as {want[0]}x{want[1]} H.264 with {T} frames")
                shutil.copyfile(sp, vp)
                copied += 1
            else:
                frames = read_video(sp)
                if len(frames) != T:
                    raise ValueError(f"{sp}: {len(frames)} frames decoded, the episode has {T}")
                if frames.shape[1:3] != tuple(want):
                    from roplay.factory.episodes.recorder import fit_image

                    frames = np.stack([fit_image(f, want, image_fit) for f in frames])
                encoders.add(encode_video(frames, vp, src.fps, crf=crf, gop=gop))
                encoded += 1
            if image_hw.setdefault(key, tuple(want)) != tuple(want):
                raise ValueError(f"{key}: episode {i} is {want}, earlier ones {image_hw[key]}")
            idx = sample_indices(T)
            if frames is None:
                frames = read_video(vp)
            st[key] = image_stats(frames[idx])
            img_eps[key].append(st[key])
        ep_rows.append({"episode_index": new_i, "tasks": [task], "length": T})
        ep_stats.append({"episode_index": new_i, "stats": st})
        sources.append({"episode_index": new_i, "source_index": i, "seed": e.get("seed"), "item": e.get("item"),
                        "kind": e.get("kind"), "teacher_ok": bool(e.get("ok")), "label": e.get("label"),
                        "state_ok": (e.get("judge") or {}).get("ok"), "length": T})
        index0 += T
    n, frames_total = len(picks), index0
    stats: Dict[str, Any] = {}
    if n:
        for k, parts in num.items():
            stats[k] = numeric_stats(np.concatenate(parts, 0))
        for k, eps in img_eps.items():
            stats[k] = aggregate_image_stats(eps)
    for k in VIDEO_KEYS.values():
        image_hw.setdefault(k, tuple(image_size) if image_size else (0, 0))
    info = info_json(fps=src.fps, robot_type=src.info.get("robot_type", "agibot_g2"), names=src.names,
                     image_hw=image_hw, episodes=n, frames=frames_total, tasks=len(tasks))
    m = out / "meta"
    (m / "info.json").write_text(json.dumps(info, indent=2))
    write_jsonl(m / "episodes.jsonl", ep_rows)
    write_jsonl(m / "tasks.jsonl", [{"task_index": j, "task": t} for j, t in enumerate(tasks)])
    write_jsonl(m / "episodes_stats.jsonl", ep_stats)
    (m / "stats.json").write_text(json.dumps(stats, indent=1))
    (m / "modality.json").write_text(json.dumps(modality_json(), indent=2))
    const = {k: [src.names[d] for d in range(DIM) if n and stats[k]["q01"][d] == stats[k]["q99"][d]]
             for k in ("observation.state", "action")}  # zero-range dimensions (RLDX normalises with q01 / q99)
    report = {"out": str(out), "episodes": n, "frames": frames_total, "tasks": len(tasks), "fps": src.fps,
              "image_hw": {k: list(v) for k, v in image_hw.items()}, "image_fit": image_fit,
              "rldx_fits": all(rldx_fits(*hw) for hw in image_hw.values()),
              "videos_copied": copied, "videos_encoded": encoded, "encoders": sorted(encoders),
              "max_timestamp_jitter_s": round(jitter, 6), "parquet": "staged (npz)" if parquet == "stage" else "written",
              "q01_eq_q99": const}
    (m / "roplay_source.json").write_text(json.dumps({**report, **extra, "episodes_from": sources}, indent=1))
    if parquet == "stage":
        (out / STAGED_MARKER).write_text(json.dumps({"staged": n, "finish": "episodes_to_lerobot21.py --finish-parquet"}))
    return report


def convert(src: str | Path, out: str | Path, *, success: str = "teacher", include_failed: bool = False,
            holdout_seeds: Optional[Iterable[int]] = None, holdout_frac: float = 0.0, split_seed: int = 0,
            image_size: Optional[Tuple[int, int]] = DEFAULT_IMAGE_SIZE, image_fit: str = "squash",
            video: str = "auto", parquet: str = "require", crf: int = 18, gop: int = 2,
            overwrite: bool = False) -> Dict[str, Any]:
    """Convert (module doc). Writes `out` (training) and, when anything is held out, `<out>_heldout`.
    image_size: (h, w) for every camera, None = keep the source's sizes. video: auto | copy | reencode.
    parquet: require (pyarrow must be importable) | stage (write the tables as npz; finish_parquet later).
    Returns a report: kept / dropped counts with reasons, the split, and each written dataset's summary."""
    if video not in ("auto", "copy", "reencode"):
        raise ValueError(f"video {video!r}: auto | copy | reencode")
    if parquet not in ("require", "stage"):
        raise ValueError(f"parquet {parquet!r}: require | stage")
    if parquet == "require":
        try:
            import pyarrow  # noqa: F401
        except ImportError as e:
            raise ParquetUnavailable(
                "pyarrow is not installed in this Python, so the parquet files cannot be written. Run the converter "
                "in the training venv, or pass parquet='stage' (--parquet stage) here and finish with "
                "`--finish-parquet <out>` where pyarrow is.") from e
    S = Source(src)
    out = Path(out)
    held_out = out.with_name(out.name + "_heldout")
    for p in (out, held_out):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists (overwrite=True / --overwrite to replace it)")
    if image_size is not None and not rldx_fits(*image_size):
        print(f"WARNING: {image_size[0]}x{image_size[1]} is not a size RLDX-1.1 keeps as is "
              f"(<= {RLDX_MAX_AREA} px, multiples of {RLDX_MULTIPLE}); it will resize / crop it itself")
    kept, dropped = [], {}
    for i, e in enumerate(S.episodes):
        ok, why = success_of(e, success)
        if ok or include_failed:
            kept.append(i)
        else:
            dropped[why] = dropped.get(why, 0) + 1
    sub = [S.episodes[i] for i in kept]
    tr, ho, held_seeds = split_by_seed(sub, holdout_seeds, holdout_frac, split_seed)
    train, heldout = [kept[j] for j in tr], [kept[j] for j in ho]
    extra = {"source": str(S.root), "success": success, "include_failed": include_failed,
             "shadows": (S.info.get("config") or {}).get("shadows"),  # the twin render setting a gate must match
             "heldout_seeds": held_seeds, "split_seed": split_seed}
    rep: Dict[str, Any] = {"source": str(S.root), "source_episodes": len(S.episodes), "success": success,
                           "include_failed": include_failed, "kept": len(kept), "dropped": dropped,
                           "heldout_seeds": held_seeds, "train": None, "heldout": None}
    kw = dict(image_size=image_size, image_fit=image_fit, video=video, parquet=parquet, crf=crf, gop=gop)
    rep["train"] = _write_dataset(S, out, train, extra={**extra, "split": "train"}, **kw)
    if heldout:
        rep["heldout"] = _write_dataset(S, held_out, heldout, extra={**extra, "split": "heldout"}, **kw)
    elif held_out.exists() and overwrite:
        shutil.rmtree(held_out)
    return rep


# --- the check --------------------------------------------------------------------------------------------------
def check_dataset(root: str | Path, decode_videos: bool = True) -> Dict[str, Any]:
    """Check a converted dataset against the v2.1 layout RLDX-1.1 reads, without lerobot. Returns
    {"ok", "errors": [...], "warnings": [...], "checked": {...}}. Parquet is read when pyarrow is importable; staged
    npz tables (parquet='stage') are checked in its place, with a warning."""
    root = Path(root)
    errs: List[str] = []
    warns: List[str] = []
    checked: Dict[str, Any] = {}
    m = root / "meta"
    for f in ("info.json", "episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl", "stats.json", "modality.json"):
        if not (m / f).is_file():
            errs.append(f"missing meta/{f}")
    if errs:
        return {"ok": False, "errors": errs, "warnings": warns, "checked": checked}
    info = json.loads((m / "info.json").read_text())
    eps = read_jsonl(m / "episodes.jsonl")
    tasks = read_jsonl(m / "tasks.jsonl")
    epst = read_jsonl(m / "episodes_stats.jsonl")
    stats = json.loads((m / "stats.json").read_text())
    mod = json.loads((m / "modality.json").read_text())
    for k in ("codebase_version", "fps", "data_path", "video_path", "chunks_size", "total_episodes", "total_frames",
              "total_tasks", "total_videos", "total_chunks", "features"):
        if k not in info:
            errs.append(f"info.json: no {k}")
    if errs:
        return {"ok": False, "errors": errs, "warnings": warns, "checked": checked}
    if info["codebase_version"] != CODEBASE_VERSION:
        errs.append(f"codebase_version {info['codebase_version']!r}, want {CODEBASE_VERSION!r}")
    feats = info["features"]
    vids = [k for k, f in feats.items() if f.get("dtype") == "video"]
    for k, (dt, shape) in {"observation.state": ("float32", [DIM]), "action": ("float32", [DIM]),
                           "timestamp": ("float32", [1]), **{c: ("int64", [1]) for c in INT_COLS}}.items():
        f = feats.get(k)
        if f is None:
            errs.append(f"features: no {k}")
        elif f.get("dtype") != dt or list(f.get("shape", [])) != shape:
            errs.append(f"features.{k}: {f.get('dtype')} {f.get('shape')}, want {dt} {shape}")
    for k in ("observation.state", "action"):
        names = (feats.get(k) or {}).get("names")
        if not isinstance(names, list) or len(names) != DIM:
            errs.append(f"features.{k}.names: want {DIM} joint names")
    for k in vids:
        f = feats[k]
        h, w = f["shape"][:2]
        vi = f.get("info", {})
        if vi.get("video.height") != h or vi.get("video.width") != w or not vi.get("video.codec"):
            errs.append(f"features.{k}.info: height / width / codec missing or not the shape's")
        if not rldx_fits(h, w):
            warns.append(f"{k}: {h}x{w} is not a size RLDX-1.1 keeps as is (<= {RLDX_MAX_AREA} px, multiples of 32)")
    if not vids:
        errs.append("no video features (a camera policy needs them)")
    # counts
    n = len(eps)
    T_total = sum(int(e["length"]) for e in eps)
    if info["total_episodes"] != n:
        errs.append(f"total_episodes {info['total_episodes']} != {n} lines in episodes.jsonl")
    if info["total_frames"] != T_total:
        errs.append(f"total_frames {info['total_frames']} != {T_total} (sum of episode lengths)")
    if info["total_tasks"] != len(tasks):
        errs.append(f"total_tasks {info['total_tasks']} != {len(tasks)} lines in tasks.jsonl")
    if info["total_videos"] != n * len(vids):
        errs.append(f"total_videos {info['total_videos']} != {n} episodes x {len(vids)} cameras")
    if [e["episode_index"] for e in eps] != list(range(n)):
        errs.append("episodes.jsonl: episode_index is not 0..N-1 in order")
    task_names = {t["task"] for t in tasks}
    if [t["task_index"] for t in tasks] != list(range(len(tasks))):
        errs.append("tasks.jsonl: task_index is not 0..K-1 in order")
    for e in eps:
        if not e.get("tasks") or any(t not in task_names for t in e["tasks"]):
            errs.append(f"episode {e['episode_index']}: tasks {e.get('tasks')} not in tasks.jsonl")
    if len(epst) != n:
        errs.append(f"episodes_stats.jsonl: {len(epst)} lines, {n} episodes")
    # stats
    for k in ("observation.state", "action"):
        s = stats.get(k)
        if not s:
            errs.append(f"stats.json: no {k}")
            continue
        for q in ("mean", "std", "min", "max", "q01", "q99"):
            if len(s.get(q, [])) != DIM:
                errs.append(f"stats.json {k}.{q}: want {DIM} values")
        if all(len(s.get(q, [])) == DIM for q in ("q01", "q99")):
            flat = [feats[k]["names"][d] if isinstance(feats[k].get("names"), list) else str(d)
                    for d in range(DIM) if s["q99"][d] - s["q01"][d] <= 0]
            if flat:
                warns.append(f"stats.json {k}: q01 == q99 on {flat} (constant in this data: check how RLDX "
                             "normalises a zero range)")
    for k in vids:
        if k not in stats:
            warns.append(f"stats.json: no {k}")
    # modality
    for part in ("state", "action"):
        g = mod.get(part)
        if not isinstance(g, dict) or not g:
            errs.append(f"modality.json: no {part} groups")
            continue
        spans = sorted((int(v["start"]), int(v["end"]), name) for name, v in g.items())
        pos = 0
        for a, b, name in spans:
            if a != pos:
                errs.append(f"modality.json {part}: {'overlap' if a < pos else 'gap'} at {min(a, pos)} ({name})")
            if b <= a:
                errs.append(f"modality.json {part}.{name}: empty slice {a}-{b}")
            pos = max(pos, b)
        if pos != DIM:
            errs.append(f"modality.json {part}: covers 0..{pos}, want 0..{DIM}")
    vmap = mod.get("video", {})
    targets = {v.get("original_key") if isinstance(v, dict) else v for v in vmap.values()}
    if targets != set(vids):
        errs.append(f"modality.json video -> {sorted(targets)}, the video features are {sorted(vids)}")
    if (mod.get("annotation", {}).get("human.task_description", {}) or {}).get("original_key") != "task_index":
        errs.append("modality.json: annotation.human.task_description.original_key is not task_index")
    # files per episode
    try:
        import pyarrow  # noqa: F401

        have_pa = True
    except ImportError:
        have_pa = False
    staged = 0
    index_next = 0
    cs = int(info["chunks_size"])
    for e in eps:
        i, T = int(e["episode_index"]), int(e["length"])
        dp = root / info["data_path"].format(episode_chunk=i // cs, episode_index=i)
        cols = None
        if dp.is_file():
            if have_pa:
                cols = read_parquet(dp)
        elif dp.with_suffix(".npz").is_file():
            staged += 1
            with np.load(dp.with_suffix(".npz")) as z:
                cols = {k: z[k] for k in z.files}
        else:
            errs.append(f"missing {dp.relative_to(root)}")
        if cols is not None:
            for k, (dt, shape) in {"observation.state": ("float32", (T, DIM)), "action": ("float32", (T, DIM)),
                                   "timestamp": ("float32", (T,)), **{c: ("int64", (T,)) for c in INT_COLS}}.items():
                v = cols.get(k)
                if v is None:
                    errs.append(f"episode {i}: no column {k}")
                elif v.shape != shape or str(v.dtype) != dt:
                    errs.append(f"episode {i} {k}: {v.dtype} {v.shape}, want {dt} {shape}")
            if not any(x.startswith(f"episode {i}") for x in errs):
                if not np.array_equal(cols["frame_index"], np.arange(T)):
                    errs.append(f"episode {i}: frame_index is not 0..T-1")
                if not np.all(cols["episode_index"] == i):
                    errs.append(f"episode {i}: episode_index column is not {i}")
                if not np.array_equal(cols["index"], index_next + np.arange(T)):
                    errs.append(f"episode {i}: index does not continue the dataset's ({index_next}..)")
                if T > 1 and np.abs(np.diff(cols["timestamp"].astype(np.float64)) - 1 / info["fps"]).max() > 1e-4:
                    errs.append(f"episode {i}: timestamps are not 1/fps apart (within 1e-4 s)")
                if not np.all((cols["task_index"] >= 0) & (cols["task_index"] < len(tasks))):
                    errs.append(f"episode {i}: task_index outside tasks.jsonl")
                g = cols["action"][:, 14:16]
                if g.size and (g.min() < -1e-6 or g.max() > 1 + 1e-6):
                    warns.append(f"episode {i}: gripper action outside 0..1")
        index_next += T
        for k in vids:
            vp = root / info["video_path"].format(episode_chunk=i // cs, video_key=k, episode_index=i)
            if not vp.is_file():
                errs.append(f"missing {vp.relative_to(root)}")
                continue
            if decode_videos:
                pr = probe_video(vp)
                h, w = feats[k]["shape"][:2]
                if pr["frames"] != T:
                    errs.append(f"{vp.relative_to(root)}: {pr['frames']} frames, episode length {T}")
                if (pr["height"], pr["width"]) != (h, w):
                    errs.append(f"{vp.relative_to(root)}: {pr['width']}x{pr['height']}, features say {w}x{h}")
    if staged:
        warns.append(f"{staged} episode table(s) staged as npz, not parquet yet (finish with --finish-parquet where "
                     "pyarrow is)")
    elif n and not have_pa:
        warns.append("pyarrow is not installed here: the parquet files exist but were not read")
    checked.update({"episodes": n, "frames": T_total, "videos": len(vids), "parquet_read": have_pa and not staged,
                    "staged_npz": staged, "videos_decoded": decode_videos})
    return {"ok": not errs, "errors": errs, "warnings": warns, "checked": checked}
