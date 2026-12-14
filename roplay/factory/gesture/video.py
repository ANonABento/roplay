"""A monocular video of a person as a pose source: MediaPipe Pose Landmarker's 3-D "world" landmarks.

Chosen by what runs on this Mac today (2026-12-09): the ping-pong track's reader (roplay.rally.pose2d: RTMW +
a person detector) needs TensorRT / torch and weights that are only on the GPU laptop, and it gives 2-D points
that need a calibrated camera to lift (roplay.rally.pose3d uses the table's lines); MediaPipe is installed in the
Ray-Ban pass's environment (~/.venvs/roplay-rayban), runs on the CPU at about real time, and gives 33 landmarks
in metres around the hips with no calibration. It is Apache-2.0 code and weights.

The model runs in that environment through scripts/factory/gesture_pose_video.py (the repo's own environment has
no mediapipe); its landmarks are kept beside the video's track so a clip is read once. Nothing is uploaded: the
video and the landmarks stay on this machine.

What a single camera gives, and what it does not (carried in the track's meta and shown in the evidence):
- depth along the camera's axis is the model's guess from body shape, the weak axis of every monocular reader;
- the person's place in the room is not there (the landmarks are hip-centred): steps are not seen;
- a body part out of frame is the model's prior, not a measurement: such keypoints are dropped (visibility under
  MIN_VISIBILITY), except the hips, which the chest frame needs and which are then marked as inferred;
- no fingers (wrist, index and pinky knuckles only).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from roplay.factory.gesture.track import PoseTrack, file_stamp

REPO = Path(__file__).resolve().parents[3]
READER = REPO / "scripts" / "factory" / "gesture_pose_video.py"
DATA = Path(os.environ.get("ROPLAY_GESTURE_DATA", Path.home() / "roplay_data" / "gestures"))
POSE_PYTHON = Path(os.environ.get("ROPLAY_POSE_PYTHON", Path.home() / ".venvs" / "roplay-rayban" / "bin" / "python"))
POSE_MODEL = Path(os.environ.get("ROPLAY_POSE_MODEL", DATA / "models" / "pose_landmarker_heavy.task"))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/"
             "pose_landmarker_heavy.task")
MODEL_LICENCE = "MediaPipe Pose Landmarker (heavy), Apache-2.0"
MIN_VISIBILITY = 0.5  # MediaPipe's own "is it in view and not hidden" score; below: not seen
READ_TIMEOUT_S = 1800.0
# MediaPipe's 33 pose landmarks -> the track's keypoints
LANDMARKS = {"nose": 0, "l_eye": 2, "r_eye": 5, "l_ear": 7, "r_ear": 8, "l_sho": 11, "r_sho": 12, "l_elb": 13,
             "r_elb": 14, "l_wri": 15, "r_wri": 16, "l_pinky": 17, "r_pinky": 18, "l_index": 19, "r_index": 20,
             "l_hip": 23, "r_hip": 24, "l_knee": 25, "r_knee": 26, "l_ank": 27, "r_ank": 28}
KEEP_UNSEEN = ("l_hip", "r_hip")  # (module doc)


def landmarks_to_track(z: Dict[str, np.ndarray], source: str = "", licence: str = "") -> PoseTrack:
    """The reader's arrays as a PoseTrack: MediaPipe's world axes (x image right, y down, z away from the camera) ->
    x toward the camera, y image right, z up. A person facing the camera then faces +x with their left on +y."""
    w, vis = np.asarray(z["world"], float), np.asarray(z["visibility"], float)
    found = np.asarray(z["found"], bool)
    p = np.stack([-w[..., 2], w[..., 0], -w[..., 1]], -1)
    joints: Dict[str, np.ndarray] = {}
    unseen: Dict[str, float] = {}
    for name, i in LANDMARKS.items():
        x = p[:, i].copy()
        seen = found & (vis[:, i] >= MIN_VISIBILITY)
        share = float(seen.mean()) if len(seen) else 0.0
        if name in KEEP_UNSEEN:
            x[~found] = np.nan
            if share < 0.5:
                unseen[name] = round(share, 2)
        else:
            x[~seen] = np.nan
            if share < 0.5:
                unseen[name] = round(share, 2)
                if share == 0.0:
                    continue
        joints[name] = x
    hips_inferred = any(n in unseen for n in KEEP_UNSEEN)
    meta = {"kind": "video", "model": str(z.get("model", "")), "size": [int(v) for v in np.asarray(z["size"]).ravel()],
            "person_found": round(float(found.mean()), 3), "mostly_unseen": unseen,
            "depth": "inferred by the pose model from one camera (the weak axis)", "fingers": False,
            "steps": "not seen (landmarks are hip-centred)",
            **({"torso_unseen": "the hips are out of frame: the pose model inferred them, so the torso's lean is "
                                "not measured"} if hips_inferred else {})}
    return PoseTrack(float(z["fps"]), joints, source, licence, meta)


class VideoSource:
    """A video file as a pose track (module doc). `model` / `python`: the landmarker file and the interpreter that
    has mediapipe (defaults: POSE_MODEL, POSE_PYTHON). `person`: "largest" (default) or "first" when several are
    in view."""

    def __init__(self, path: str | Path, licence: str = "", label: Optional[str] = None,
                 model: Optional[str | Path] = None, python: Optional[str | Path] = None,
                 person: Optional[str] = None, cache: Optional[str | Path] = None):
        self.path = Path(path).expanduser()
        self.licence, self.label = licence, label
        self.model = Path(model).expanduser() if model else POSE_MODEL
        self.python = Path(python).expanduser() if python else POSE_PYTHON
        self.person = person or "largest"
        self.cache_dir = Path(cache).expanduser() if cache else DATA / "tracks"

    def _cache(self) -> Path:
        key = hashlib.sha1(repr((file_stamp(self.path), self.model.name, self.person)).encode()).hexdigest()[:10]
        return self.cache_dir / f"{self.path.stem}.{key}.landmarks.npz"

    def landmarks(self) -> Dict[str, np.ndarray]:
        out = self._cache()
        if not out.is_file():
            if not self.path.is_file():
                raise FileNotFoundError(f"no video at {self.path}")
            if not self.python.is_file():
                raise RuntimeError(f"no pose-reader environment at {self.python} (it needs mediapipe, opencv and "
                                   f"numpy; set ROPLAY_POSE_PYTHON)")
            if not self.model.is_file():
                raise RuntimeError(f"no pose model at {self.model}: download {MODEL_URL} there ({MODEL_LICENCE}), "
                                   f"or set ROPLAY_POSE_MODEL")
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(self.python), str(READER), str(self.path), str(out), "--model", str(self.model),
                   "--person", self.person]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=READ_TIMEOUT_S)
            if run.returncode != 0 or not out.is_file():
                raise RuntimeError(f"the pose reader failed on {self.path.name}: {(run.stderr or run.stdout)[-400:]}")
        with np.load(out, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def read(self) -> PoseTrack:
        what = f"video {self.path.name}" + (f", {self.label}" if self.label else "")
        t = landmarks_to_track(self.landmarks(), f"{what} (pose: {MODEL_LICENCE})", self.licence)
        if not len(t) or t.meta["person_found"] == 0:
            raise ValueError(f"{self.path.name}: no person found in any frame")
        return t

    def describe(self) -> Dict[str, Any]:
        return {"kind": "video", "file": file_stamp(self.path), "model": self.model.name, "person": self.person}
