"""Render the drive-posture rehearsal so the user can judge "natural" (nav4, user 12-15).

Runs `drive_posture.rehearse` in the twin (the working crouch -> stand upright + chest carry -> hold -> crouch back,
arms kept tucked) at the demo table, records the joints every FRAME_DT, and writes under docs/research/img/:

    drive_posture_<tag>_stills.jpg     the three stances (work crouch / drive / crouch after) from 3 angles
    drive_posture_<tag>_sequence.jpg   one strip of the stand-up and one of the crouch, every SEQ_N-th frame
    drive_posture_<tag>.gif            the whole transition from the 3/4 view (small)

    .venv/bin/python scripts/drive_posture_render.py [--scene open|demo_table] [--scale 1.0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roplay.runtime.navigation import drive_posture as dp  # noqa: E402

FRAME_DT = 0.1  # s of twin time between recorded frames
W, H = 480, 400  # px per view
GIF_W, GIF_H = 300, 250
SEQ_N = 6  # frames per strip
GIF_STEP = 3  # every 3rd frame in the gif (real time kept: each shown GIF_STEP x FRAME_DT)
# (name, azimuth deg, elevation deg, distance m): the robot faces +x (the table)
VIEWS = (("front", 180.0, -12.0, 2.4), ("side", 90.0, -8.0, 2.4), ("three-quarter", 140.0, -18.0, 2.6))


def record(meas, scale: float):
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

    frames, marks, last = [], {}, [-1.0]
    model = {}

    def grab(r) -> None:
        model.setdefault("m", r.m)
        t = float(r.d.time)
        if t - last[0] >= FRAME_DT:
            last[0] = t
            frames.append(r.d.qpos.copy())

    rec = dp.rehearse(meas, _snapshot_joints(SNAPSHOT), scale=scale, frames=grab)
    # the stand stream's frames come first, then the hold, then the crouch: split on the recorded tick counts
    rate = 1.0 / FRAME_DT
    n_stand = int(round(rec["stand"].get("stream_s", 0) * rate))
    n_hold = int(round(1.0 * rate))
    marks = {"work": 0, "drive": min(n_stand, len(frames) - 1), "after": len(frames) - 1,
             "crouch_from": min(n_stand + n_hold, len(frames) - 1)}
    return model["m"], frames, marks, rec


def lookat(m, d) -> np.ndarray:
    b = next((i for i in range(m.nbody) if m.body(i).name.startswith("body_link")), 0)
    p = d.xpos[b].copy()
    p[2] = 0.75
    return p


def render(m, qpos: np.ndarray, view, renderer: mujoco.Renderer, label: str = "") -> Image.Image:
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    _, cam.azimuth, cam.elevation, cam.distance = view
    cam.lookat[:] = lookat(m, d)
    renderer.update_scene(d, camera=cam)
    img = Image.fromarray(renderer.render())
    if label:
        ImageDraw.Draw(img).text((8, 6), label, fill=(255, 255, 255))
    return img


def grid(rows) -> Image.Image:
    w, h = rows[0][0].size
    out = Image.new("RGB", (w * max(len(r) for r in rows), h * len(rows)), (0, 0, 0))
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            out.paste(im, (j * w, i * h))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=("open", "demo_table"), default="demo_table")
    ap.add_argument("--scale", type=float, default=1.0, help="share of the natural speeds (1.0: the target speed)")
    ap.add_argument("--out", default=str(ROOT / "docs/research/img"))
    args = ap.parse_args(argv)
    from roplay.runtime.g2.carry_pose_test import DEMO_TABLE, _open_floor
    from roplay.sim.tabletop import load

    meas = load(DEMO_TABLE) if args.scene == "demo_table" else _open_floor(load(DEMO_TABLE))
    m, frames, marks, rec = record(meas, args.scale)
    tag = f"{args.scene}_1215"
    out = Path(args.out)
    r = mujoco.Renderer(m, H, W)
    stances = (("work crouch", marks["work"]), ("drive: upright + chest carry", marks["drive"]),
               ("crouch after (arms tucked)", marks["after"]))
    rows = [[render(m, frames[i], v, r, f"{name} | {v[0]}") for v in VIEWS] for name, i in stances]
    grid(rows).save(out / f"drive_posture_{tag}_stills.jpg", quality=85)

    def strip(a: int, b: int, what: str):
        idx = np.linspace(a, b, SEQ_N).round().astype(int)
        return [render(m, frames[i], VIEWS[2], r, f"{what} t={(i - a) * FRAME_DT:.1f} s") for i in idx]
    seq = grid([strip(marks["work"], marks["drive"], "stand"), strip(marks["crouch_from"], marks["after"], "crouch")])
    seq.save(out / f"drive_posture_{tag}_sequence.jpg", quality=85)
    r.close()

    rg = mujoco.Renderer(m, GIF_H, GIF_W)
    gif = [render(m, q, VIEWS[2], rg) for q in frames[::GIF_STEP]]
    rg.close()
    gif[0].save(out / f"drive_posture_{tag}.gif", save_all=True, append_images=gif[1:],
                duration=int(GIF_STEP * FRAME_DT * 1000), loop=0, optimize=True)
    print(json.dumps({"ok": rec["ok"], "frames": len(frames), "stand_s": rec["stand"].get("stream_s"),
                      "crouch_s": rec["crouch"].get("stream_s"), "stand_check": rec["stand"]["check"],
                      "crouch_check": rec["crouch"]["check"], "hits": rec["hits"]}, indent=1))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
