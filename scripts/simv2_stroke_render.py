"""Run 3 stage 5: the "looks natural" check -- a human-shaped low-cap stroke (roplay.rally.stroke_shape) beside the
straight one for the same ball and choice, and the procedural hitter's stroke, side-on, at the same times from
contact; plus the blade / hand paths in the stroke frame (e1 the return's way out, e3 up).

The robot strokes are real planner output in the twin (cap 1.0 rad/s: a twin parameter), each through check_plan.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/simv2_stroke_render.py --out out/ping_pong/simv2/stroke_render
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

ROOT = Path(__file__).resolve().parents[1]
TIMES = (-0.30, -0.20, -0.10, 0.0, 0.10, 0.20)


def capture(n_want=3):
    import roplay.rally.lowcap as L
    from roplay.rally.swing import check_plan

    sys.path.insert(0, str(ROOT / "scripts"))
    import rally_eval

    sys.argv = ["x", "--mode", "lowcap", "--spread", "0.15", "--contact", "published", "--predictor", "spin", "--spin-prior", "dm",
                "--ready", str(ROOT / "docs/research/ping_pong_run2_1206/ready_p2_c1.0.json"), "--dm", str(ROOT / "data/pingpong/rallies.json"),
                "--cap", "1.0", "--shots", "gentle", "--seeds", "2", "--balls", "6", "--shape", "human", "--out", "/tmp/_render.json"]
    cap = {}
    rally_eval.main_lowcap = lambda a: cap.update(a=a)
    rally_eval.main()
    got = []
    orig = L.LowCapStroke._build

    def build(self, ch, t_go, state, lim, pre=None, shaped=False):
        plan, why = orig(self, ch, t_go, state, lim, pre, shaped)
        if shaped and plan is not None and pre is None and len(got) < n_want and check_plan(plan, self.rally, lim).ok:
            st, _ = orig(self, ch, t_go, state, lim, pre, False)
            if st is not None and check_plan(st, self.rally, lim).ok:
                got.append((self, plan, st, ch))
        return plan, why

    L.LowCapStroke._build = build
    rally_eval.one_seed_lowcap((2, cap["a"]))
    L.LowCapStroke._build = orig
    return got


def main():
    from play_rally_clip import viz_model

    from roplay.rally import ball_physics as bp
    from roplay.rally.human import J, HumanMocap, Style, synth_stroke
    from roplay.rally.stroke_shape import HUMAN_SHAPES, stroke_frame
    from roplay.rally.twin import RallyTwin

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/ping_pong/simv2/stroke_render")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    got = capture()
    if not got:
        print("no shaped + straight pair captured")
        return
    lc, shaped, straight, ch = got[0]
    r = lc.rally
    names = r.names
    tw = RallyTwin(seed=2, vel_override=1.0, stand_name="rally_stand")
    m, to_world = viz_model(tw)
    d = mujoco.MjData(m)
    W, H = 360, 300
    ren = mujoco.Renderer(m, H, W)
    m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
    look = to_world(ch.p_ball)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance, cam.lookat[:] = 90, -8, 1.6, look
    pm = m.body_mocapid[m.body("viz_paddle").id]
    bm = m.body_mocapid[m.body("viz_ball").id]
    base_q = {n: float(tw.robot.d.joint(n).qpos[0]) for n in names}

    def blade(plan, t):
        p, R = r.kin.fk(plan.at(t, names))
        return r.table.to_table(p), R

    def robot_tile(plan, t, trail):
        q = plan.at(t, names)
        for n in names:
            d.joint(n).qpos[0] = q[n]
        mujoco.mj_forward(m, d)
        p, R = blade(plan, t)
        d.mocap_pos[pm] = to_world(p)
        qq = np.zeros(4)
        mujoco.mju_mat2Quat(qq, (tw.table.R.T @ r.table.rot_to_table(R)).flatten())
        d.mocap_quat[pm] = qq
        d.mocap_pos[bm] = to_world(ch.p_ball) if t <= 0 else to_world(ch.p_ball + np.array([1.0, 0, 0.3]) * t * 4)
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=cam)
        sc = ren.scene
        for pt in trail:  # the blade's path over the whole stroke (yellow dots)
            if sc.ngeom >= sc.maxgeom:
                break
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.006, 0, 0]), to_world(pt),
                                np.eye(3).flatten(), np.array([1, 0.85, 0.1, 1], np.float32))
            sc.ngeom += 1
        return ren.render().copy()

    def trail(plan):
        ts = np.arange(max(plan.t_start, plan.t_contact - 0.5), min(plan.t_end, plan.t_contact + 0.35), 0.01)
        return [blade(plan, t)[0] for t in ts]

    # the human: the procedural hitter's stroke for a comparable shot, turned to the robot's end (180 deg about z)
    rng = np.random.default_rng(4)
    vel = np.array([-5.0, 0.3, 1.2])
    clip = synth_stroke(np.array([1.5, 0.1, 0.3]), vel, np.array([0, -60.0, 0]), Style(), rng)
    Rz = np.diag([-1.0, -1.0, 1.0])
    off = ch.p_ball - Rz @ np.array([1.5, 0.1, 0.3])
    clip.joints = clip.joints @ Rz.T + off
    from roplay.sim.ping_pong_scene import _mjcf

    hm = HumanMocap(clip)
    xml = _mjcf().replace("  </worldbody>", hm.xml() + "\n  </worldbody>")
    xml = xml.replace("<worldbody>", f'<visual><global offwidth="{W}" offheight="{H}"/></visual>\n  <worldbody>', 1)
    mh = mujoco.MjModel.from_xml_string(xml)
    dh = mujoco.MjData(mh)
    renh = mujoco.Renderer(mh, H, W)
    camh = mujoco.MjvCamera()
    camh.azimuth, camh.elevation, camh.distance, camh.lookat[:] = 90, -8, 2.2, ch.p_ball
    from roplay.rally.human import racket_from_hand

    htrail = [racket_from_hand(clip.at(t), clip.hand)[0] for t in np.arange(-0.5, 0.35, 0.01)]

    def human_tile(t):
        hm.set(mh, dh, clip.at(t))
        mujoco.mj_forward(mh, dh)
        renh.update_scene(dh, camera=camh)
        sc = renh.scene
        for pt in htrail:
            if sc.ngeom >= sc.maxgeom:
                break
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.008, 0, 0]), np.asarray(pt, float),
                                np.eye(3).flatten(), np.array([1, 0.85, 0.1, 1], np.float32))
            sc.ngeom += 1
        return renh.render().copy()

    rows = [("procedural human (turned to the robot's end)", [human_tile(t) for t in TIMES]),
            ("G2, human-shaped", [robot_tile(shaped, shaped.t_contact + t, trail(shaped)) for t in TIMES]),
            ("G2, straight", [robot_tile(straight, straight.t_contact + t, trail(straight)) for t in TIMES])]
    grid = Image.new("RGB", (W * len(TIMES), (H + 22) * len(rows)), (20, 20, 20))
    dr = ImageDraw.Draw(grid)
    for k, (label, tiles) in enumerate(rows):
        y = k * (H + 22)
        dr.text((6, y + 4), label, fill=(255, 255, 255))
        for i, (t, im) in enumerate(zip(TIMES, tiles)):
            grid.paste(Image.fromarray(im), (i * W, y + 22))
            dr.text((i * W + 6, y + 26), f"t = {t:+.2f} s", fill=(255, 255, 0))
    grid.save(out / "side_by_side.jpg", quality=88)

    # paths in the stroke frame (e1-e3 plane), each from contact
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E = stroke_frame(ch.p_ball, ch.land)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for plan, lab, col in ((shaped, "G2 human-shaped", "#1f77b4"), (straight, "G2 straight", "#7f7f7f")):
        ts = np.arange(max(plan.t_start, plan.t_contact - 0.5), min(plan.t_end, plan.t_contact + 0.35), 0.005)
        P = np.array([E @ (blade(plan, t)[0] - blade(plan, plan.t_contact)[0]) for t in ts])
        ax[0].plot(P[:, 0] * 100, P[:, 2] * 100, color=col, label=lab)
    Eh = stroke_frame(Rz @ np.array([1.5, 0.1, 0.3]) + off, Rz @ np.array([1.5, 0.1, 0.3]) + off + Rz @ vel)
    ts = np.arange(-0.5, 0.35, 0.005)
    c0 = racket_from_hand(clip.at(0.0), clip.hand)[0]
    Ph = np.array([Eh @ (racket_from_hand(clip.at(t), clip.hand)[0] - c0) for t in ts])
    ax[1].plot(Ph[:, 0] * 100, Ph[:, 2] * 100, color="#d62728", label="procedural human racket")
    for k, (bk, fw) in HUMAN_SHAPES.items():
        if k == "fh":
            for axx, sc in ((ax[0], 10), (ax[1], 40)):
                axx.annotate("", xy=(bk[0] * sc, bk[2] * sc), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#2ca02c"))
                axx.annotate("", xy=(fw[0] * sc, fw[2] * sc), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#2ca02c"))
    for axx, t in zip(ax, ("G2 blade (cap 1.0 rad/s, twin)", "human racket")):
        axx.set_xlabel("e1: the return's way out (cm)")
        axx.set_ylabel("e3: up (cm)")
        axx.set_title(t + "; green: the seed directions")
        axx.axhline(0, color="#ccc", lw=0.5)
        axx.axvline(0, color="#ccc", lw=0.5)
        axx.set_aspect("equal")
        axx.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "paths.png", dpi=110)
    from roplay.rally.stroke_shape import blade_dirs

    info = {"shaped": blade_dirs(lc, shaped, ch), "straight": blade_dirs(lc, straight, ch), "contact": ch.p_ball.round(3).tolist(),
            "pairs_captured": len(got)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
