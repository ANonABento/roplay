"""Render a rally in the twin as a GIF: the G2, the table, the ball and the paddle, replayed from a run.

    .venv/bin/python scripts/play_rally_clip.py --vel 2.5 --rallies 3 --out out/ping_pong/rally.gif

Twin only. The rally runs as usual (roplay.rally.rally_play); every tick records the robot's
joints, the ball and the paddle; a viewing-only MuJoCo model (the G2 + table, net, ball, paddle
as mocap bodies) replays it from two cameras.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from roplay.rally import ballistics as bl
from roplay.rally.rally_play import play_rally
from roplay.rally.swing import Limits
from roplay.rally.twin import RallyTwin
from roplay.sim.g2_model import load_model


def viz_model(tw: RallyTwin):
    spec = load_model()
    wb = spec.worldbody
    T = tw.table

    def to_world(p_table):
        return T.to_base(p_table) + np.array([0.0, 0.0, 0.041])

    c = to_world([0.0, 0.0, -0.0125])
    yaw = np.arctan2(T.R[1, 0], T.R[0, 0])
    q = [np.cos(-yaw / 2), 0, 0, np.sin(-yaw / 2)]
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[bl.TABLE_X, bl.TABLE_Y, 0.0125], pos=c, quat=q,
                rgba=[0.05, 0.2, 0.45, 1], contype=0, conaffinity=0)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, bl.TABLE_Y + 0.15, bl.NET_H / 2],
                pos=to_world([0, 0, bl.NET_H / 2]), quat=q, rgba=[0.9, 0.9, 0.9, 0.45], contype=0, conaffinity=0)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.005, bl.TABLE_Y, 0.002], pos=to_world([0, 0, 0.001]), quat=q,
                rgba=[1, 1, 1, 1], contype=0, conaffinity=0)
    ball = wb.add_body(name="viz_ball", mocap=True)
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], rgba=[1, 0.55, 0.1, 1], contype=0, conaffinity=0)
    pad = wb.add_body(name="viz_paddle", mocap=True)
    pad.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0775, 0.0775, 0.006], rgba=[0.75, 0.05, 0.05, 1], contype=0, conaffinity=0)
    floor = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], rgba=[0.35, 0.35, 0.38, 1], contype=0, conaffinity=0)
    floor.pos = [0.0, 0.0, 0.0]
    m = spec.compile()
    return m, to_world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vel", type=float, default=2.5)
    ap.add_argument("--acc", type=float, default=25.0)
    ap.add_argument("--jerk", type=float, default=600.0)
    ap.add_argument("--cap", type=float, default=3.6, help="twin-only command cap (vendor's lowest joint: 3.6)")
    ap.add_argument("--rallies", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="out/ping_pong/rally.gif")
    ap.add_argument("--keep", choices=["all", "returns", "best"], default="best",
                    help="best: only the longest rally; returns: every rally with a return; all")
    ap.add_argument("--spread", type=float, default=0.15, help="the person places shots this far left/right of the middle")
    a = ap.parse_args()

    tw = RallyTwin(seed=a.seed, vel_override=a.cap, stand_name="rally_stand")
    tw.rally_mode = True
    tw.rally_spread = a.spread
    lim = Limits(a.vel, a.acc, a.jerk)
    names = [tw.robot.m.joint(i).name for i in range(tw.robot.m.njnt)
             if tw.robot.m.joint(i).name and tw.robot.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    rec, cur = [], []
    orig = tw.rally.on_tick

    def hook(now):
        orig(now)
        qd = {n: float(tw.robot.d.joint(n).qpos[0]) for n in names}
        cur.append((now, qd, tw.scene.ball_pos().copy(), tw.blade.copy(), tw.blade_R.copy(), tw.rally.phase.value))

    tw.rally.on_tick = hook
    results = []
    for k in range(a.rallies):
        cur.clear()
        r = play_rally(tw.rally, lim, max_hits=10)
        results.append((r.outcome, r.rally_hits))
        print(f"rally {k}: {r.outcome} ({r.abort_reason}), {r.rally_hits} returns", flush=True)
        if a.keep == "all" or (a.keep == "returns" and r.rally_hits > 0):
            rec.append((list(cur), r))
        elif a.keep == "best" and r.rally_hits > 0 and (not rec or r.rally_hits > rec[0][1].rally_hits):
            rec[:] = [(list(cur), r)]
    if not rec:
        print("no rally with a return to show; try --keep all or another seed")
        return

    m, to_world = viz_model(tw)
    d = mujoco.MjData(m)
    W, H = 640, 360
    ren = mujoco.Renderer(m, H, W)
    m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
    m.vis.headlight.diffuse[:] = [0.7, 0.7, 0.7]
    cams = []
    # behind the robot (a player's view of the incoming ball), and side-on (the swing in profile)
    for az, el, dist, look in ((0, -18, 3.0, to_world([-1.0, 0.0, 0.25])), (90, -6, 2.9, to_world([-0.95, 0.0, 0.25]))):
        c = mujoco.MjvCamera()
        c.azimuth, c.elevation, c.distance, c.lookat[:] = az, el, dist, look
        cams.append(c)
    bm = m.body_mocapid[m.body("viz_ball").id]
    pm = m.body_mocapid[m.body("viz_paddle").id]
    frames = []
    for ticks, r in rec:
        for i in range(0, len(ticks), 3):  # 10 ms ticks -> ~33 fps
            now, qd, ball, blade, R, phase = ticks[i]
            for n, v in qd.items():
                try:
                    d.joint(n).qpos[0] = v
                except KeyError:
                    pass
            mujoco.mj_forward(m, d)
            d.mocap_pos[bm] = to_world(ball)
            d.mocap_pos[pm] = to_world(blade)
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, (tw.table.R.T @ R).flatten())
            d.mocap_quat[pm] = qq
            mujoco.mj_forward(m, d)
            row = []
            for c in cams:
                ren.update_scene(d, camera=c)
                row.append(ren.render().copy())
            img = Image.fromarray(np.concatenate(row, axis=1))
            dr = ImageDraw.Draw(img)
            dr.text((8, 8), f"twin, plan {a.vel} rad/s  t={now:6.2f}s  {phase}   rally ended: {r.outcome}, "
                            f"{r.rally_hits} return(s)", fill=(255, 255, 255))
            frames.append(img.resize((W, H // 2)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=30, loop=0)
    print(f"{len(frames)} frames -> {out}; rallies: {results}")


if __name__ == "__main__":
    main()
