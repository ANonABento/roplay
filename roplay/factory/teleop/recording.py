"""A raw teleoperation recording ("roplay_teleop/1"): what a recorder on the robot writes, before any resampling.

One folder per episode. Each stream keeps its OWN timestamps (seconds on one shared clock, named in the meta), so
the intake can see dropped frames, late streams and clock trouble; nothing is resampled or aligned by the recorder.

    <episode>/
        meta.json          RecordingMeta: task line, operator's verdict, layout id, streams and their nominal rates
        joints.npz         t (N,) float64 s; names (J,) the robot's own joint names (any order);
                           position (N, J) measured rad; command (N, J) the targets sent, rad;
                           gripper_names (G,) end effector names; gripper_position (N, G) measured and
                           gripper_command (N, G) sent, both in the robot's own gripper units
        <camera>.mp4       colour frames of one robot camera (the profile's camera name, e.g. head_color)
        <camera>.t.npy     (F,) float64 s: when each frame was taken, same clock as joints.npz

Why not write roplay_episodes/1 on the robot: that format is one synchronous table at the training rate. Real
streams are not synchronous (100 Hz joints, 30 Hz cameras, each with its own latency), and a recorder that aligns
them hides exactly the faults the intake must reject (validate.py).

`from_frame_table` wraps an episode that is already one synchronous table (one row per tick: joints, action and
one frame per camera). RLWRLD RRC's data saver writes such tables (LeRobot v2.1: observation.joint_position,
action, observation.images.<camera>, next.success, at the session rate). There every stream shares the table's
timestamps, so drops show only as repeated rows; the validator's stale checks cover that case. NOT BUILT: the
reader from an RRC dataset to `from_frame_table`. It needs what does not exist yet: RRC's G2 + OmniPicker config
(joint order, gripper units, camera names).

    rec = Recording.open(folder)                 # meta + joint arrays; videos are read lazily, frame by frame
    for i, frame in rec.frames("head_color"): ...
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

FORMAT = "roplay_teleop/1"
META, JOINTS = "meta.json", "joints.npz"
JOINT_KEYS = ("t", "names", "position", "command", "gripper_names", "gripper_position", "gripper_command")


class StreamMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rate_hz: float = Field(gt=0)  # the nominal rate the recorder asked for
    size: Optional[Tuple[int, int]] = None  # cameras: (width, height) of the frames as recorded


class RecordingMeta(BaseModel):
    model_config = ConfigDict(extra="allow")  # a recorder may add its own notes (device, software versions)

    format: str = FORMAT
    embodiment_id: str  # the robot profile the joint and camera names belong to
    task: str  # the task line the policy will be given
    # the operator's verdict at the end of the episode: True = the task was done, False = it was not; None = nobody
    # said (the intake refuses such an episode: an unlabelled demo teaches nothing)
    operator_ok: Optional[bool] = None
    # which arrangement of the scene this episode shows (the operator bumps it whenever the items are moved): whole
    # layouts are held out from training, as whole table seeds are for twin episodes
    layout: int = Field(ge=0)
    clock: str = "robot"  # the one clock every stream's timestamps are on
    device: str = ""  # what the operator drove the robot with (words)
    joints: StreamMeta
    cameras: Dict[str, StreamMeta] = Field(default_factory=dict)
    notes: str = ""


@dataclass
class Recording:
    """One raw episode in memory: the meta, the joint arrays, and where each camera's frames come from."""

    meta: RecordingMeta
    t: np.ndarray  # (N,) s
    names: List[str]
    position: np.ndarray  # (N, J)
    command: np.ndarray  # (N, J)
    gripper_names: List[str]
    gripper_position: np.ndarray  # (N, G)
    gripper_command: np.ndarray  # (N, G)
    camera_t: Dict[str, np.ndarray] = field(default_factory=dict)  # camera -> (F,) s
    videos: Dict[str, Path] = field(default_factory=dict)  # camera -> its video file
    root: Optional[Path] = None
    synchronous: bool = False  # every stream shares one frame table (from_frame_table): no per-stream clocks

    @property
    def name(self) -> str:
        return self.root.name if self.root is not None else "recording"

    @classmethod
    def open(cls, root: str | Path) -> "Recording":
        root = Path(root)
        raw = json.loads((root / META).read_text())
        if raw.get("format") != FORMAT:
            raise ValueError(f"{root}: format {raw.get('format')!r}, expected {FORMAT!r}")
        meta = RecordingMeta.model_validate(raw)
        with np.load(root / JOINTS, allow_pickle=False) as z:
            missing = [k for k in JOINT_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{root / JOINTS}: missing {missing}")
            a = {k: z[k] for k in JOINT_KEYS}
        cams_t, videos = {}, {}
        for cam in meta.cameras:
            tp, vp = root / f"{cam}.t.npy", root / f"{cam}.mp4"
            if not tp.is_file() or not vp.is_file():
                raise FileNotFoundError(f"{root}: camera {cam} is in the meta but {tp.name} / {vp.name} is missing")
            cams_t[cam], videos[cam] = np.load(tp).astype(np.float64), vp
        return cls(meta=meta, t=a["t"].astype(np.float64), names=[str(n) for n in a["names"]],
                   position=a["position"].astype(np.float64), command=a["command"].astype(np.float64),
                   gripper_names=[str(n) for n in a["gripper_names"]],
                   gripper_position=a["gripper_position"].astype(np.float64),
                   gripper_command=a["gripper_command"].astype(np.float64), camera_t=cams_t, videos=videos, root=root)

    def frames(self, camera: str) -> Iterator[Tuple[int, np.ndarray]]:
        """(index, RGB frame) of one camera, decoded one at a time (a wrist camera's episode does not fit in memory
        at full size)."""
        import cv2

        cap = cv2.VideoCapture(str(self.videos[camera]))
        try:
            i = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    return
                yield i, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                i += 1
        finally:
            cap.release()


def write_recording(root: str | Path, meta: RecordingMeta, *, t: Sequence[float], names: Sequence[str],
                    position: np.ndarray, command: np.ndarray, gripper_names: Sequence[str],
                    gripper_position: np.ndarray, gripper_command: np.ndarray,
                    cameras: Optional[Mapping[str, Tuple[Sequence[float], np.ndarray]]] = None) -> Path:
    """Write one raw episode. cameras: {camera: (timestamps (F,), frames (F, h, w, 3) uint8 RGB)}; the videos are
    written with the episode dataset's own encoder at the camera's nominal rate (the timestamps are the truth)."""
    from roplay.factory.episodes.dataset import _write_mp4

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cameras = dict(cameras or {})
    if set(cameras) != set(meta.cameras):
        raise ValueError(f"cameras given {sorted(cameras)} but the meta lists {sorted(meta.cameras)}")
    np.savez_compressed(root / JOINTS, t=np.asarray(t, np.float64), names=np.asarray(list(names), dtype=str),
                        position=np.asarray(position, np.float64), command=np.asarray(command, np.float64),
                        gripper_names=np.asarray(list(gripper_names), dtype=str),
                        gripper_position=np.asarray(gripper_position, np.float64),
                        gripper_command=np.asarray(gripper_command, np.float64))
    for cam, (ts, frames) in cameras.items():
        frames = np.asarray(frames)
        if len(ts) != len(frames):
            raise ValueError(f"{cam}: {len(ts)} timestamps for {len(frames)} frames")
        _write_mp4(root / f"{cam}.mp4", frames, meta.cameras[cam].rate_hz)
        np.save(root / f"{cam}.t.npy", np.asarray(ts, np.float64))
    (root / META).write_text(json.dumps(meta.model_dump(mode="json"), indent=1))
    return root


def find_recordings(root: str | Path) -> List[Path]:
    """Every episode folder under `root` (any depth: sessions may be folders of episodes), sorted by path."""
    root = Path(root)
    return sorted(p.parent for p in root.rglob(META) if (p.parent / JOINTS).is_file())


def listing(root: str | Path) -> List[Tuple[str, int]]:
    """(relative path, size) of every file under `root`: what a stage hashes to notice new or changed demos."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted((str(p.relative_to(root)), p.stat().st_size) for p in root.rglob("*") if p.is_file())


def from_frame_table(meta: RecordingMeta, *, t: np.ndarray, names: Sequence[str], position: np.ndarray,
                     command: np.ndarray, gripper_names: Sequence[str], gripper_position: np.ndarray,
                     gripper_command: np.ndarray, videos: Mapping[str, Path], root: Optional[Path] = None) -> Recording:
    """A Recording from one synchronous frame table (every stream on the table's timestamps)."""
    t = np.asarray(t, np.float64)
    return Recording(meta=meta, t=t, names=list(names), position=np.asarray(position, np.float64),
                     command=np.asarray(command, np.float64), gripper_names=list(gripper_names),
                     gripper_position=np.asarray(gripper_position, np.float64),
                     gripper_command=np.asarray(gripper_command, np.float64),
                     camera_t={c: t.copy() for c in videos}, videos={c: Path(p) for c, p in videos.items()},
                     root=root, synchronous=True)


def as_dict(rec: Recording) -> Dict[str, Any]:
    """The joint arrays as write_recording takes them (tests and tools that edit a recording and write it back)."""
    return {"t": rec.t, "names": rec.names, "position": rec.position, "command": rec.command,
            "gripper_names": rec.gripper_names, "gripper_position": rec.gripper_position,
            "gripper_command": rec.gripper_command}
