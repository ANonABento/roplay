"""Read a person's body pose from a video with MediaPipe Pose Landmarker (Apache-2.0), locally: one .npz of landmarks.

Run by the environment that has mediapipe (the repo's own .venv does not: the Ray-Ban pass's is
~/.venvs/roplay-rayban). It imports nothing from the repo, so any environment with mediapipe + opencv + numpy runs
it. roplay.factory.gesture.video calls it and turns the .npz into a pose track; nothing leaves this machine.

    ~/.venvs/roplay-rayban/bin/python scripts/factory/gesture_pose_video.py clip.mp4 out.npz \
        --model ~/roplay_data/gestures/models/pose_landmarker_heavy.task

Output arrays (T frames, 33 MediaPipe pose landmarks):
    world       (T, 33, 3)  metres, origin at the hip centre, MediaPipe's axes (x: image right, y: down, z: away)
    image       (T, 33, 3)  normalised image x, y and relative depth
    visibility  (T, 33)     0..1
    found       (T,)        a person was found in the frame
    fps, size (w, h), model (file name), frames (the video frame index of each row)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

N_LANDMARKS = 33


def read(video: Path, model: Path, every: int = 1, person: str = "largest"):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=4)
    world, image, vis, found, frames = [], [], [], [], []
    with vision.PoseLandmarker.create_from_options(opts) as pl:
        k = -1
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            k += 1
            if k % every:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = pl.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(round(k * 1000.0 / fps)))
            W = np.full((N_LANDMARKS, 3), np.nan)
            I = np.full((N_LANDMARKS, 3), np.nan)  # noqa: E741
            V = np.zeros(N_LANDMARKS)
            if res.pose_landmarks:
                # which person: the one who fills most of the frame (the subject), unless told "first"
                def area(lms):
                    xs, ys = [p.x for p in lms], [p.y for p in lms]
                    return (max(xs) - min(xs)) * (max(ys) - min(ys))

                i = 0 if person == "first" else int(np.argmax([area(p) for p in res.pose_landmarks]))
                W = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[i]], float)
                I = np.array([[p.x, p.y, p.z] for p in res.pose_landmarks[i]], float)  # noqa: E741
                V = np.array([p.visibility for p in res.pose_landmarks[i]], float)
            world.append(W)
            image.append(I)
            vis.append(V)
            found.append(bool(res.pose_landmarks))
            frames.append(k)
    cap.release()
    return {"world": np.array(world, np.float32), "image": np.array(image, np.float32),
            "visibility": np.array(vis, np.float32), "found": np.array(found, bool), "frames": np.array(frames, int),
            "fps": np.float64(fps / every), "size": np.array([w, h], int), "model": np.array(model.name)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", type=Path, required=True, help="pose_landmarker_*.task")
    ap.add_argument("--every", type=int, default=1, help="read every n-th frame")
    ap.add_argument("--person", default="largest", choices=("largest", "first"))
    a = ap.parse_args()
    out = read(a.video.expanduser(), a.model.expanduser(), a.every, a.person)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"{a.video.name}: {len(out['found'])} frames at {float(out['fps']):.1f} fps, person found in "
          f"{int(out['found'].sum())}; wrote {a.out}")


if __name__ == "__main__":
    main()
