"""A body pose track: where a person's upper-body and head keypoints are over time, and the one door it comes in by.

A `PoseTrack` is keypoints in metres in a z-up frame (any heading: the retargeter works relative to the person's
own chest), at a fixed frame rate, with where it came from and its licence. Every source of human motion is a
`PoseTrackSource` (`read() -> PoseTrack`): a mocap file (roplay.factory.gesture.mocap), a monocular video
(roplay.factory.gesture.video), or a track somebody already saved (`TrackFile`). `source(spec)` builds one from a
job's options, so a clip filmed tomorrow comes in exactly as today's mocap does:

    {"kind": "asf_amc", "asf": ".../141.asf", "amc": ".../141_16.amc"}
    {"kind": "video", "path": ".../wave.mp4"}
    {"kind": "track", "path": ".../wave.npz"}

Keypoints. The body names are the COCO ones the ping-pong pose reader already uses (roplay.rally.human.COCO17:
shoulders, elbows, wrists, hips, nose, ears ...), plus two knuckles per hand (index and pinky, roplay.rally.human's
names): with the wrist they give the hand's direction and the palm's normal. REQUIRED are the ones no retarget
works without; the others are used where a source has them (NaN / absent: not seen), and what was missing is
reported, not guessed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from roplay.rally.human import COCO17

SIDES = ("l", "r")
KNUCKLES = ("index", "pinky")  # MCP knuckles (roplay.rally.human.HAND_PTS has the middle one too)
HAND_POINTS = tuple(f"{s}_{k}" for s in SIDES for k in KNUCKLES)
KEYPOINTS = tuple(COCO17) + HAND_POINTS
# without these there is no chest frame: a track missing one is refused
REQUIRED = ("l_sho", "r_sho", "l_hip", "r_hip")
ARM_POINTS = ("sho", "elb", "wri")  # per side: an arm is read where all three are seen (a head-and-shoulders clip has none)
HEAD_POINTS = ("nose", "l_ear", "r_ear")  # the head's orientation needs all three
LEG_POINTS = ("l_knee", "r_knee", "l_ank", "r_ank")
TRACK_FORMAT = "roplay_pose_track/1"


@dataclass
class PoseTrack:
    """Keypoints over time. `joints[name]` is (T, 3) metres, z up; a keypoint the source does not have is absent,
    one it lost for some frames is NaN there."""
    fps: float
    joints: Dict[str, np.ndarray]
    source: str = ""  # what it is, in words ("CMU mocap 141_16, Wave Hello")
    licence: str = ""  # the source's licence, as its owner states it
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.joints = {k: np.asarray(v, float) for k, v in self.joints.items()}
        n = {len(v) for v in self.joints.values()}
        if len(n) > 1:
            raise ValueError(f"keypoints of different lengths: {sorted(n)}")
        if bad := [k for k, v in self.joints.items() if v.ndim != 2 or v.shape[1] != 3]:
            raise ValueError(f"keypoints that are not (T, 3): {bad}")
        if not self.fps > 0:
            raise ValueError(f"fps {self.fps!r}")

    def __len__(self) -> int:
        return len(next(iter(self.joints.values()))) if self.joints else 0

    @property
    def duration_s(self) -> float:
        return max(0, len(self) - 1) / self.fps

    def t(self) -> np.ndarray:
        return np.arange(len(self)) / self.fps

    def has(self, *names: str) -> bool:
        """Every named keypoint is there and seen in at least one frame."""
        return all(n in self.joints and np.isfinite(self.joints[n]).all(axis=1).any() for n in names)

    def missing(self) -> List[str]:
        return [n for n in REQUIRED if not self.has(n)]

    def cut(self, start_s: float, end_s: float) -> "PoseTrack":
        """The part from start_s to end_s (clamped to the track)."""
        a = int(np.clip(round(start_s * self.fps), 0, max(0, len(self) - 1)))
        b = int(np.clip(round(end_s * self.fps), a + 1, len(self)))
        return PoseTrack(self.fps, {k: v[a:b + 1] for k, v in self.joints.items()}, self.source, self.licence,
                         {**self.meta, "cut_s": [round(a / self.fps, 3), round(min(b, len(self) - 1) / self.fps, 3)]})

    def with_joints(self, joints: Mapping[str, np.ndarray], fps: Optional[float] = None, **meta: Any) -> "PoseTrack":
        return PoseTrack(self.fps if fps is None else fps, dict(joints), self.source, self.licence,
                         {**self.meta, **meta})


def save_track(track: PoseTrack, path: str | Path) -> Path:
    """One .npz: the keypoints, and a JSON header with the rate, the source and its licence."""
    path = Path(path)
    head = {"format": TRACK_FORMAT, "fps": track.fps, "source": track.source, "licence": track.licence,
            "meta": track.meta, "joints": sorted(track.joints)}
    np.savez_compressed(path, header=np.array(json.dumps(head, default=str)),
                        **{f"j_{k}": v.astype(np.float32) for k, v in track.joints.items()})
    return path


def load_track(path: str | Path) -> PoseTrack:
    with np.load(Path(path), allow_pickle=False) as z:
        head = json.loads(str(z["header"]))
        if head.get("format") != TRACK_FORMAT:
            raise ValueError(f"{path}: not a pose track ({head.get('format')!r}, want {TRACK_FORMAT})")
        joints = {k: z[f"j_{k}"].astype(float) for k in head["joints"]}
    return PoseTrack(float(head["fps"]), joints, head.get("source", ""), head.get("licence", ""), head.get("meta", {}))


@runtime_checkable
class PoseTrackSource(Protocol):
    """Anything that gives a person's pose track. `describe()` is what a factory stage hashes to know the source
    changed (paths, sizes, settings): JSON-able."""

    def read(self) -> PoseTrack: ...

    def describe(self) -> Dict[str, Any]: ...


def file_stamp(path: str | Path) -> List[Any]:
    """[path, size, mtime] of a source file ([path, None, None] when it is not there): a change re-runs the stage."""
    p = Path(path).expanduser()
    return [str(p), p.stat().st_size, int(p.stat().st_mtime)] if p.is_file() else [str(p), None, None]


class TrackFile:
    """A pose track saved before (`save_track`): the reader's output kept, or a track made by another tool."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def read(self) -> PoseTrack:
        return load_track(self.path)

    def describe(self) -> Dict[str, Any]:
        return {"kind": "track", "file": file_stamp(self.path)}


def _asf_amc(spec: Mapping[str, Any]) -> PoseTrackSource:
    from roplay.factory.gesture.mocap import CMU_FPS, AsfAmcSource

    return AsfAmcSource(spec["asf"], spec["amc"], fps=float(spec.get("fps", CMU_FPS)), licence=spec.get("licence"),
                        label=spec.get("label"))


def _video(spec: Mapping[str, Any]) -> PoseTrackSource:
    from roplay.factory.gesture.video import VideoSource

    return VideoSource(spec["path"], licence=spec.get("licence", ""), label=spec.get("label"),
                       model=spec.get("model"), python=spec.get("python"), person=spec.get("person"))


# kind -> how a job's options become a source. A new reader (BVH, SMPL, another pose model) is a new entry
SOURCES: Dict[str, Callable[[Mapping[str, Any]], PoseTrackSource]] = {
    "asf_amc": _asf_amc,
    "video": _video,
    "track": lambda spec: TrackFile(spec["path"]),
}


def source(spec: Mapping[str, Any]) -> PoseTrackSource:
    """The source a job's options name ({"kind": ..., ...}, module doc)."""
    kind = spec.get("kind")
    if kind not in SOURCES:
        raise ValueError(f"unknown pose source kind {kind!r} (kinds: {', '.join(SOURCES)})")
    try:
        return SOURCES[kind](spec)
    except KeyError as e:
        raise ValueError(f"a {kind!r} pose source needs {e.args[0]!r}") from None


def keep_seen(names: Sequence[str], track: PoseTrack) -> List[str]:
    return [n for n in names if track.has(n)]
