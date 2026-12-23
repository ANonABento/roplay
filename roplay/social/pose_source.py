"""The watcher's pose input, behind one small interface so the model can be swapped.

    class PoseSource(Protocol):
        name: str
        def detect(self, rgb: np.ndarray, t: float) -> PoseFrame: ...
        def close(self) -> None: ...

A `PoseFrame` is the people seen in one image: per person, COCO-17 keypoints (roplay.rally.human.COCO17 names) in
image pixels with a 0..1 confidence each, the person's box and a score. 2-D only: what every reader in the repo
gives (MediaPipe's image landmarks, RTMW's) and all the watcher's rules need. Anything model-specific stays inside
its adapter.

Adapters here:
- `MediaPipeWorker`: MediaPipe Pose Landmarker in its own process (scripts/social/pose_worker.py, run by the
  environment that has mediapipe, ~/.venvs/roplay-rayban, as roplay.factory.gesture.video does). A long-lived
  worker: the model loads once, frames go over a pipe. Local; nothing is uploaded.
- `TwinTruth`: the twin person's own joints projected into the camera (no model): the ground truth the watcher's
  rules are tested against, and the number a real model is compared with.
- RTMW (roplay.rally.pose2d.PoseModel + PersonDetector) fits the same door (`detect` = detector boxes -> the
  133-keypoint model -> its first 17); not wired here: its weights and TensorRT are on the GPU laptop only.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from roplay.rally.human import COCO17, J

REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "scripts" / "social" / "pose_worker.py"
# MediaPipe's 33 pose landmarks -> COCO-17 (roplay.factory.gesture.video.LANDMARKS, the same numbering)
MEDIAPIPE_TO_COCO = {"nose": 0, "l_eye": 2, "r_eye": 5, "l_ear": 7, "r_ear": 8, "l_sho": 11, "r_sho": 12, "l_elb": 13,
                     "r_elb": 14, "l_wri": 15, "r_wri": 16, "l_hip": 23, "r_hip": 24, "l_knee": 25, "r_knee": 26,
                     "l_ank": 27, "r_ank": 28}
WORKER_START_S = 60.0  # the model's first load (the heavy landmarker, ~30 MB)
WORKER_FRAME_S = 10.0  # one frame, worst case


@dataclass
class PersonPose:
    kp: Dict[str, np.ndarray]  # COCO name -> (x, y) image pixels
    conf: Dict[str, float]  # COCO name -> 0..1
    score: float  # the person as a whole, 0..1

    def seen(self, name: str, at_least: float) -> bool:
        return name in self.kp and self.conf.get(name, 0.0) >= at_least and bool(np.all(np.isfinite(self.kp[name])))

    @property
    def box(self) -> Tuple[float, float, float, float]:
        pts = np.array([v for v in self.kp.values() if np.all(np.isfinite(v))])
        if not len(pts):
            return (np.nan,) * 4
        return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


@dataclass
class PoseFrame:
    t: float  # the image's stamp (the camera's clock)
    size: Tuple[int, int]  # w, h
    people: List[PersonPose] = field(default_factory=list)
    model_ms: float = 0.0  # time in the model (excludes the pipe)
    wall_ms: float = 0.0  # time for the whole call, pipe included

    def main_person(self) -> Optional[PersonPose]:
        """The person the robot attends to: the largest in view."""
        if not self.people:
            return None

        def area(p: PersonPose) -> float:
            x0, y0, x1, y1 = p.box
            return 0.0 if not np.isfinite(x0) else (x1 - x0) * (y1 - y0)

        return max(self.people, key=area)


class PoseSource(Protocol):
    name: str

    def detect(self, rgb: np.ndarray, t: float) -> PoseFrame: ...

    def close(self) -> None: ...


class _Worker:
    """A pose model in its own process, speaking scripts/social/pose_worker.py's protocol. `index`: COCO name -> the
    model's landmark index."""

    index: Dict[str, int] = {}

    def _start(self, cmd: List[str]) -> None:
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        ready = self._read(WORKER_START_S)
        if not ready.get("ready"):
            raise RuntimeError(f"the pose worker did not start: {ready}")
        self.start_s = time.perf_counter() - t0

    def _read(self, timeout_s: float) -> dict:
        import select

        r, _, _ = select.select([self.proc.stdout], [], [], timeout_s)
        if not r:
            raise TimeoutError(f"the pose worker gave nothing in {timeout_s:g} s")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the pose worker ended")
        return json.loads(line)

    def detect(self, rgb: np.ndarray, t: float) -> PoseFrame:
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        self.proc.stdin.write((json.dumps({"t": float(t), "w": w, "h": h}) + "\n").encode())
        self.proc.stdin.write(np.ascontiguousarray(rgb[..., :3], np.uint8).tobytes())
        self.proc.stdin.flush()
        out = self._read(WORKER_FRAME_S)
        people = []
        for p in out.get("people", []):
            pts = np.asarray(p["image"], float)
            kp = {n: pts[i, :2] * (w, h) for n, i in self.index.items()}
            conf = {n: float(pts[i, 3]) for n, i in self.index.items()}
            people.append(PersonPose(kp, conf, float(p.get("score", 0.0))))
        return PoseFrame(float(t), (w, h), people, float(out.get("ms", 0.0)), (time.perf_counter() - t0) * 1000.0)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write((json.dumps({"quit": True}) + "\n").encode())
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001 -- closing: make sure it is gone
                self.proc.kill()


class MediaPipeWorker(_Worker):
    """MediaPipe Pose Landmarker in a worker process (module doc). `python`, `model`: the interpreter with mediapipe
    and the landmarker file (defaults: roplay.factory.gesture.video's POSE_PYTHON and POSE_MODEL)."""

    index = MEDIAPIPE_TO_COCO

    def __init__(self, python: Optional[Path] = None, model: Optional[Path] = None, max_people: int = 2):
        from roplay.factory.gesture.video import POSE_MODEL, POSE_PYTHON

        self.python, self.model = Path(python or POSE_PYTHON), Path(model or POSE_MODEL)
        if not self.python.is_file():
            raise RuntimeError(f"no pose-worker environment at {self.python} (needs mediapipe; ROPLAY_POSE_PYTHON)")
        if not self.model.is_file():
            raise RuntimeError(f"no pose model at {self.model} (ROPLAY_POSE_MODEL)")
        self.name = f"mediapipe:{self.model.stem}"
        self._start([str(self.python), str(WORKER), "--model", str(self.model), "--max-people", str(max_people)])


# RTMPose / RTMW (mmdeploy ONNX, public weights from download.openmmlab.com) with a YOLOX-nano person detector:
# name -> (pose model folder under the models dir, its input WxH)
RTM_MODELS = {
    "rtmpose-s": ("rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504", "192x256"),
    "rtmpose-m": ("rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504", "192x256"),
    "rtmw-l": ("rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122", "288x384"),
}
RTM_DETECTOR = "yolox_nano_8xb8-300e_humanart-40f6f0d0"
RTM_WORKER = REPO / "scripts" / "social" / "rtm_worker.py"
POSE_ENV = Path(os.environ.get("ROPLAY_RTM_PYTHON", Path.home() / ".venvs" / "roplay-pose" / "bin" / "python"))
MODELS_DIR = Path(os.environ.get("ROPLAY_SOCIAL_MODELS", Path.home() / "roplay_data" / "social" / "models"))


class RTMPoseWorker(_Worker):
    """RTMPose-s / -m (body7) or RTMW-l (cocktail14) with YOLOX-nano, ONNX Runtime CPU, in a worker process.
    Confidence is the SimCC peak (not a probability: compare thresholds per model)."""

    index = {n: i for i, n in enumerate(COCO17)}

    def __init__(self, name: str, threads: int = 2):
        folder, size = RTM_MODELS[name]

        def onnx(d: str) -> Path:
            hits = sorted((MODELS_DIR / d).rglob("end2end.onnx"))
            if not hits:
                raise RuntimeError(f"no end2end.onnx under {MODELS_DIR / d} (download its mmdeploy zip there)")
            return hits[0]

        self.name = name
        self._start([str(POSE_ENV), str(RTM_WORKER), "--pose", str(onnx(folder)), "--det", str(onnx(RTM_DETECTOR)),
                     "--size", size, "--threads", str(threads)])


class TwinTruth:
    """The twin person's own joints projected into the camera: `joints_at(t)` -> (len(JOINTS), 3) world points or
    None, `camera(t)` -> (position (3,), rotation world<-camera (3, 3) with the camera looking along -z, y up as
    MuJoCo's cameras do, fovy degrees). Keypoints behind the camera or out of the image are dropped; confidence 1."""

    name = "twin_truth"

    def __init__(self, joints_at: Callable[[float], Optional[np.ndarray]],
                 camera: Callable[[float], Tuple[np.ndarray, np.ndarray, float]]):
        self.joints_at, self.camera = joints_at, camera

    def detect(self, rgb: np.ndarray, t: float) -> PoseFrame:
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        joints = self.joints_at(t)
        people = []
        if joints is not None:
            pos, R, fovy = self.camera(t)
            f = 0.5 * h / np.tan(np.radians(fovy) / 2)
            kp, conf = {}, {}
            for n in COCO17:
                p = joints[J[n]]
                if not np.all(np.isfinite(p)):
                    continue
                c = R.T @ (p - pos)  # camera frame: x right, y up, looking along -z
                if c[2] >= -1e-3:
                    continue
                x, y = w / 2 + f * c[0] / -c[2], h / 2 - f * c[1] / -c[2]
                if 0 <= x < w and 0 <= y < h:
                    kp[n], conf[n] = np.array([x, y]), 1.0
            if kp:
                people.append(PersonPose(kp, conf, 1.0))
        ms = (time.perf_counter() - t0) * 1000.0
        return PoseFrame(float(t), (w, h), people, ms, ms)

    def close(self) -> None:
        pass


def mujoco_camera(m, d, name: str) -> Callable[[float], Tuple[np.ndarray, np.ndarray, float]]:
    """`TwinTruth`'s camera from a MuJoCo camera (its pose as the data has it now)."""
    cid = m.camera(name).id

    def cam(_t: float):
        return d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy(), float(m.cam_fovy[cid])

    return cam


def time_source(src: PoseSource, frames: Sequence[np.ndarray]) -> Dict[str, float]:
    """Per-frame time of `src` on these images (ms): median and p90 of the model alone and of the whole call."""
    model, wall = [], []
    for k, img in enumerate(frames):
        pf = src.detect(img, k * 0.1)
        model.append(pf.model_ms)
        wall.append(pf.wall_ms)
    return {"n": len(frames), "model_ms_median": float(np.median(model)), "model_ms_p90": float(np.percentile(model, 90)),
            "wall_ms_median": float(np.median(wall)), "wall_ms_p90": float(np.percentile(wall, 90))}
