"""Finger-count stills for the speech-sight bench (roplay.social.speech_sight_bench): the MuJoCo Menagerie Shadow Hand
(a local copy; $SHADOW_HAND_DIR, default ~/howtorobot/third_party/mujoco_menagerie/shadow_hand) holding up N fingers,
rendered 640 x 400 like the head camera, on two backdrops, from three angles. A PROXY for a person's hand (the clips
have only 0, 1, 5 and 10 raised fingers): a 5-fingered robot hand, not skin. Fingers not counted are curled; the
thumb is folded across the palm unless it counts. Files: shadow_<backdrop>_<k>_n<N>.jpg.

    .venv/bin/python scripts/social/shadow_hand_stills.py ~/roplay_data/social/speech_sight_stills
"""
import os
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

HAND = Path(os.path.expanduser(os.environ.get("SHADOW_HAND_DIR", "~/howtorobot/third_party/mujoco_menagerie/shadow_hand")))
FINGERS = ["FF", "MF", "RF", "LF"]
CURL = {"J3": 1.5, "J2": 1.5, "J1": 1.4}  # rad, clipped to each joint's range: a curled finger
THUMB_IN = {"THJ5": 0.6, "THJ4": 1.2, "THJ2": 0.6, "THJ1": 1.2}  # rad, clipped: the thumb across the palm
BACKDROPS = {"grey": "0.75 0.75 0.72 1", "wood": "0.55 0.40 0.28 1"}
# (fingers up, which, thumb up)
SETS = [(0, [], False), (1, ["FF"], False), (2, ["FF", "MF"], False), (3, ["FF", "MF", "RF"], False),
        (4, ["FF", "MF", "RF", "LF"], False), (5, ["FF", "MF", "RF", "LF"], True), (2, ["FF"], True),
        (3, ["FF", "MF"], True)]
W, H = 640, 400  # the head camera's frame (configs/robots/agibot_g2_omnipicker.yaml head_color)


def pose(m, d, up, thumb_up):
    d.qpos[:] = 0
    for f in FINGERS:
        if f not in up:
            for j, v in CURL.items():
                d.joint(f"rh_{f}{j}").qpos = min(v, m.joint(f"rh_{f}{j}").range[1])
    if not thumb_up:
        for j, v in THUMB_IN.items():
            r = m.joint(f"rh_{j}").range
            d.joint(f"rh_{j}").qpos = float(np.clip(v, r[0], r[1]))
    mujoco.mj_forward(m, d)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for bg, rgba in BACKDROPS.items():
        sp = mujoco.MjSpec.from_file(str(HAND / "right_hand.xml"))
        sp.visual.global_.offwidth, sp.visual.global_.offheight = W, H
        sp.visual.headlight.ambient = [0.45, 0.45, 0.45]
        g = sp.worldbody.add_geom()
        g.type, g.size, g.pos = mujoco.mjtGeom.mjGEOM_BOX, [0.01, 2, 2], [0.6, 0, 0]
        g.rgba = [float(x) for x in rgba.split()]
        g.contype = g.conaffinity = 0
        lt = sp.worldbody.add_light()
        lt.pos, lt.dir = [-1, 0, 1], [1, 0, -1]
        sp.body("rh_forearm").quat = [1, 0, 0, 0]  # fingers up, the palm toward the camera
        m = sp.compile()
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, H, W)
        for k, (n, fs, th) in enumerate(SETS):
            pose(m, d, fs, th)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = d.body("rh_palm").xpos + np.array([0, 0, 0.07])
            cam.distance, cam.azimuth, cam.elevation = 0.5, (k % 3 - 1) * 15, -5
            r.update_scene(d, cam)
            cv2.imwrite(str(out / f"shadow_{bg}_{k}_n{n}.jpg"), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main(Path(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/roplay_data/social/speech_sight_stills")))
