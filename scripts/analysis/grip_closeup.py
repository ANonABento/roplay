"""Run 8 renders: the grip close-up -- the twin's OmniPicker (official meshes) holding the paddle at a grip's ready pose,
two views (across the fingers, and along the pads' normal), one column per grip. Twin only.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/grip_closeup.py --out docs/research/ping_pong_run8_1208/grip_closeup.png \\
        --grip "A|0 0 0|handle|docs/research/ping_pong_run8_1208/ready/A_hold_c1.0.json" \\
        --grip "B|0 90 0|in_hand|docs/research/ping_pong_run8_1208/ready/B_hold_c1.0.json"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("play_rally_clip", ROOT / "scripts" / "play_rally_clip.py")
prc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prc)

COLOURS = {"blade": [0.8, 0.05, 0.05, 1], "handle": [0.55, 0.4, 0.25, 1], "tube": [0.15, 0.45, 0.85, 0.85],
           "sleeve": [0.95, 0.75, 0.1, 0.85]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grip", action="append", required=True, help="LABEL|TILT TWIST OFFSET|GRIP|READY.json")
    ap.add_argument("--size", type=int, default=520)
    ap.add_argument("--dist", type=float, default=0.42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from roplay.embodiment.profile import load_profile
    from roplay.rally import mount as mnt
    from roplay.rally.natural import stance_posture
    from roplay.rally.twin import RallyTwin

    post = stance_posture(load_profile("agibot_g2_omnipicker"))
    cols, info = [], []
    for g in a.grip:
        label, mt, grip, ready = g.split("|")
        t, w, o = (float(x) for x in mt.split())
        tw = RallyTwin(seed=0, stand_name="rally_stand", contact="published", posture=post, standoff=0.764,
                       mount={"tilt": t, "twist": w, "offset": o, "model": "body", "grip": grip,
                              "handle_box": mnt.MEASURED_HANDLE_M})
        q = {k: float(v) for k, v in json.loads(Path(ready).read_text())["q"].items()}
        parts = mnt.parts(tw.cfg)
        m, to_world = prc.viz_model(tw, extra_boxes=[(f"viz8_{p.name}", p.size, COLOURS.get(p.name, [0.7, 0.7, 0.7, 1])) for p in parts])
        d = mujoco.MjData(m)
        d.mocap_pos[m.body_mocapid[m.body("viz_paddle").id]] = [9, 9, -9]  # the clip's own paddle parked
        d.mocap_pos[m.body_mocapid[m.body("viz_ball").id]] = [9, 9, -9]
        allq = dict(zip(tw.robot.profile.joints, tw.robot.joint_positions(list(tw.robot.profile.joints))))
        allq.update(q)
        for n, v in allq.items():
            try:
                d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
            except KeyError:
                pass
        pos, Rb = tw.kin.fk(q)  # blade, base frame
        T = tw.table
        bw = to_world(T.to_table(pos))
        Rw = T.R.T @ T.rot_to_table(Rb)
        qq = np.zeros(4)
        for p in parts:
            mid = m.body_mocapid[m.body(f"viz8_{p.name}").id]
            d.mocap_pos[mid] = bw + Rw @ p.centre
            mujoco.mju_mat2Quat(qq, (Rw @ p.R).flatten())
            d.mocap_quat[mid] = qq.copy()
        mujoco.mj_forward(m, d)
        R_tool_b, tcp_b = mnt.tool_in_blade(tw.cfg)
        tcp_w = bw + Rw @ tcp_b
        Rt = Rw @ R_tool_b  # tool axes in the world
        m.vis.global_.offwidth, m.vis.global_.offheight = max(a.size, 640), max(a.size, 480)
        m.vis.headlight.ambient[:] = [0.55, 0.55, 0.55]
        ren = mujoco.Renderer(m, a.size, a.size)
        panes = []
        look = tcp_w + Rt[:, 2] * 0.06
        for name, v in (("across the fingers (tool x)", -Rt[:, 0]), ("along the pads' normal (tool y)", -Rt[:, 1])):
            v = v / np.linalg.norm(v)
            c = mujoco.MjvCamera()
            c.lookat[:] = look
            c.distance = a.dist
            c.azimuth = float(np.degrees(np.arctan2(v[1], v[0])))
            c.elevation = float(np.degrees(np.arcsin(np.clip(v[2], -1, 1))))
            ren.update_scene(d, camera=c)
            img = Image.fromarray(ren.render().copy())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, a.size, 22], fill=(0, 0, 0))
            dr.text((6, 4), f"{label}: view {name}", fill=(255, 255, 255), font=prc._font(14))
            panes.append(np.asarray(img))
        cols.append(np.concatenate(panes, axis=0))
        s = mnt.summary(tw.cfg)
        info.append({"label": label, "grip": grip, "mount": [t, w, o], "ready": ready, "face_normal_tool": s["face_normal_tool"],
                     "mass_kg": s["mass_kg"], "joint7": q.get("idx67_arm_r_joint7"), "joint5": q.get("idx65_arm_r_joint5")})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(cols, axis=1)).save(out)
    (out.with_suffix(".json")).write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
