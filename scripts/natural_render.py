"""Run 5 renders: before (run 4's robot) | after (the natural stance / prior / strokes) | a human reference, at the same
time from contact, from two cameras (side view, behind the robot). Twin only; caps above 0.3 rad/s are twin parameters.

Both robots play real twin rallies (as rally_eval --mode lowcap: nothing staged), same seed and feed; the k-th
return of each is shown aligned on its contact (t = 0). The human is the reference player from the published joint
angles (roplay.rally.natural.reference_player: a kinematic picture of the numbers, not a recording, and not hitting
this ball), standing where the robot stands.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/natural_render.py --cap 1.0 --out docs/research/ping_pong_natural_1207/c1.0_side_by_side \\
        --after "--stance --prior --ready R.json --lib-ready L.json --chain --waist 0.8"

Writes <out>.mp4, <out>.gif, <out>_sheet.jpg (backswing / contact / follow-through stills) and <out>.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("play_rally_clip", ROOT / "scripts" / "play_rally_clip.py")
prc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prc)

P2 = ROOT / "docs/research/ping_pong_run2_1206/ready_p2_c1.0.json"


def cfg_parser():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--ready", default=str(P2))
    ap.add_argument("--lib-ready", default=None)
    ap.add_argument("--stance", action="store_true")
    ap.add_argument("--standoff", type=float, default=None)
    ap.add_argument("--prior", action="store_true")
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--waist", type=float, default=None)
    ap.add_argument("--waist-limit", type=float, default=0.5)
    ap.add_argument("--mount", type=float, nargs=3, default=None)  # run 6: paddle mount (tilt, twist, offset), rigid model
    ap.add_argument("--paddle-grip", default="handle", choices=["handle", "in_hand", "sleeve", "tube"])  # run 7 (run 8: tube)
    ap.add_argument("--handle", default="profile", choices=["profile", "measured"])  # run 8: the measured real handle
    ap.add_argument("--grip-slip", action="store_true")  # run 7: the paddle turns in the fingers (twin only)
    ap.add_argument("--grip-contact", default="pad", choices=["pad", "vtip"])  # run 8
    ap.add_argument("--reach-margin", type=float, default=None)  # run 6
    ap.add_argument("--split-step", default=None)  # run 6: ready JSON with a split_set
    ap.add_argument("--prior-iters", type=int, default=None)  # run 6
    ap.add_argument("--residual", default=None, help="stroke learning (twin only): a residual policy .npz (roplay.rally.stroke_residual)")
    return ap


def _mount(c):
    m = ({"tilt": c.mount[0], "twist": c.mount[1], "offset": c.mount[2], "model": "body", "grip": c.paddle_grip}
         if c.mount else ({"model": "body", "grip": c.paddle_grip} if c.paddle_grip != "handle" else None))
    if m is not None and c.handle == "measured":  # run 8
        from roplay.rally.mount import MEASURED_HANDLE_M

        m["handle_box"] = MEASURED_HANDLE_M
    return m


def setup(cap: float, seed: int, spread: float, shots: str, c):
    """rally_eval --mode lowcap's setup (P2 configuration) + run 5's options."""
    import roplay.rally.rally_play as rp
    from roplay.embodiment.profile import load_profile
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.natural import WaistTurn, stance_posture, use_natural_kin
    from roplay.rally.swing import FAST_MARGIN, Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin
    from roplay.robot.safety import position_violations

    post = stance_posture(load_profile("agibot_g2_omnipicker")) if c.stance else None
    tw = RallyTwin(seed=seed, vel_override=None if cap <= 0.3 + 1e-9 else cap, stand_name="rally_stand", contact="published",
                   posture=post, standoff=c.standoff,
                   mount=_mount(c))
    if c.prior:
        from roplay.rally.natural import HumanPrior

        use_natural_kin(tw, HumanPrior(iters=c.prior_iters) if c.prior_iters is not None else None)
    tw.rally_mode, tw.rally_spread = True, spread
    r = tw.rally
    r.spin_prior_kind = "dm"
    q_r = {k: float(v) for k, v in json.loads(Path(c.ready).read_text())["q"].items()}
    if position_violations(r.kin.profile, q_r) or not r.gate.pose(q_r, FAST_MARGIN).ok:
        raise SystemExit("ready pose refused by the gate / position rules")
    r._q_rally_ready = q_r
    from roplay.rally import mount as mnt

    if mnt.reposed(tw.cfg):  # run 6: as rally_eval (zone poses from the ready pose, the route fallback); run 7: in-hand too
        lim = None if c.reach_margin is None else float(r.cfg.person_reach_m) - float(c.reach_margin)
        r.zone_shifts = mnt.zones_from_ready(r, q_r, lim)
    if mnt.reposed(tw.cfg) or tw.cfg.paddle_model == "body":
        mnt.install_route_fallback(r)
    q_l = {k: float(v) for k, v in json.loads(Path(c.lib_ready).read_text())["q"].items()} if c.lib_ready else rp.ready_pose(r)
    r.swing_lib = SwingLibrary.build_or_load(r, q_l)
    # the waist after the library (as rally_eval): planner poses are re-solved with the waist-coupled IK
    waist = WaistTurn(tw, gain=c.waist, limit=c.waist_limit, q_ref=q_r).install() if c.waist else None
    if c.split_step:
        from roplay.rally.split_step import SplitStep

        SplitStep.from_ready_json(c.split_step).install(r)
    r.predictor, r.ball_prm = "spin", tw.scene.air
    if c.reach_margin is not None:  # run 6, as rally_eval: plans keep the paddle this far inside the person rule
        r.reach_limit_m = float(r.cfg.person_reach_m) - float(c.reach_margin)
    lc = LowCapStroke(r).install()
    lc.chain = bool(c.chain)
    if c.grip_slip:  # run 7, as rally_eval --grip-slip
        from roplay.rally.grip_slip import GripSlip

        tw.grip_slip = GripSlip(tw, contact=c.grip_contact)
        tick0 = r.on_tick

        def tick_slip(now, _t=tick0, _g=tw.grip_slip):
            if _t:
                _t(now)
            _g.tick(now)

        r.on_tick = tick_slip
    if c.residual:  # stroke learning: the learned residual on the planner's choice (check_plan or the planner's stroke)
        from roplay.rally import stroke_residual as sr

        sr.install(lc, sr.ResidualPolicy.load(c.residual))
    if shots == "dm":
        sys.path.insert(0, str(ROOT / "scripts"))
        from rally_eval import dm_shot_at

        from roplay.rally.shot_data import load_dm_shots

        rows = load_dm_shots(str(prc.DM))
        rows = [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))]
        rng = np.random.default_rng(seed + 100)
        gentle = tw.human.shot_at
        tw.human.shot_at = lambda t: dm_shot_at(t, rng, rows, tw.human.prm) or gentle(t)
    lim = Limits(0.93 * cap, 25.0, 600.0)
    return tw, (lambda: rp.play_rally(r, lim, max_hits=8)), waist


def record_full(tw, play, n_balls, max_rallies):
    """prc.record, but the joints of the whole robot (torso, both arms, head) every tick."""
    return prc.record(tw, play, n_balls, max_rallies)


def returns_of(tw, ticks, ends):
    balls = prc.balls_of(tw, ticks, ends)
    out = []
    for b in balls:
        if b["returned"] and b.get("contact_t") is not None:
            out.append(b)
    return out


def natural_scores(tw, names, ticks, t_c):
    """(ready U, contact U, stroke features) of one stroke from the recorded ticks."""
    from roplay.rally.natural import (CONTACT_BANDS, READY_BANDS, RobotSkeleton, features, robot_seg_speed, stroke_features,
                                      unnaturalness)

    sk = RobotSkeleton(tw.kin, tw.table)
    T = np.array([x[0] for x in ticks])
    sel = np.flatnonzero((T >= t_c - 0.6) & (T <= t_c + 0.45))
    Q = np.array([ticks[k][1] for k in sel])
    qd = lambda row: {n: float(v) for n, v in zip(names, row)}  # noqa: E731
    pts = [sk.points(qd(row)) for row in Q]
    series = {n: Q[:, i] for i, n in enumerate(names)}
    st = stroke_features(T[sel], pts, t_c, robot_seg_speed(T[sel], series))
    kc = int(np.argmin(np.abs(T[sel] - t_c)))
    Uc = unnaturalness(features(pts[kc]), CONTACT_BANDS)[0]
    Ur = unnaturalness(features(sk.points(tw.rally._q_rally_ready)), READY_BANDS)[0]
    return Ur, Uc, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--shots", choices=["gentle", "dm"], default="gentle")
    ap.add_argument("--spread", type=float, default=0.15)
    ap.add_argument("--balls", type=int, default=10)
    ap.add_argument("--show", type=int, default=2, help="returns shown (k-th return of each robot, aligned)")
    ap.add_argument("--before", default="", help="rally options of the 'before' robot (default: run 4's P2 configuration)")
    ap.add_argument("--after", required=True, help="rally options of the 'after' robot, e.g. '--stance --prior --ready R --lib-ready L --chain --waist 0.8'; 'none': today's robot and the human only")
    ap.add_argument("--before-label", default="before: run 4")
    ap.add_argument("--after-label", default="after: run 5 (natural)")
    ap.add_argument("--t0", type=float, default=-0.7)
    ap.add_argument("--t1", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--fps", type=int, default=25, help="video fps: every 10 ms tick -> 0.25x speed")
    ap.add_argument("--gif-width", type=int, default=600)
    ap.add_argument("--gif-fps", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from roplay.rally.human import JOINTS, body_segments
    from roplay.rally.natural import reference_clip

    cp = cfg_parser()
    robots = ["before"] if a.after == "none" else ["before", "after"]  # "none": today's robot vs the human only
    cfgs = {"before": cp.parse_args(shlex.split(a.before))}
    if a.after != "none":
        cfgs["after"] = cp.parse_args(shlex.split(a.after))
    runs = {}
    for key, c in cfgs.items():
        tw, play, waist = setup(a.cap, a.seed, a.spread, a.shots, c)
        names, ticks, ends = record_full(tw, play, a.balls, 4 * a.balls)
        rets = returns_of(tw, ticks, ends)
        print(f"{key}: {len(rets)} returns of {a.balls} balls; faults {tw.robot.health()}", flush=True)
        runs[key] = (tw, names, ticks, rets, waist)
    n_show = min([a.show] + [len(runs[k][3]) for k in robots])
    if n_show == 0:
        raise SystemExit("no returns to show")
    # one viewing model: the G2 + scene + the reference player's capsules (mocap)
    twb = runs["before"][0]
    sh = twb.gate.shoulder_table.copy()
    ref = reference_clip(sh + np.array([0.0, 0.0, 0.12]))
    T = twb.table
    to_w = lambda p: (np.asarray(p, float) - T.t) @ T.R + np.array([0.0, 0.0, 0.041])  # noqa: E731
    segs0 = body_segments(to_w(ref.at(0.0)), "r")
    # run 6: a mount's adapter parts (neck / socket, grip block) as extra mocap boxes; the plain handle hidden for it
    from roplay.rally import mount as mnt

    adapt = {k: [p for p in mnt.parts(runs[k][0].cfg) if p.name in ("neck", "grip", "sleeve", "tube")] for k in robots
             if mnt.adapter_needed(runs[k][0].cfg) or mnt.grip_of(runs[k][0].cfg) in ("sleeve", "tube")}
    sizes = {}
    for k, ps in adapt.items():
        for p in ps:
            sizes.setdefault(p.name, p.size)
    m, to_world = prc.viz_model(twb, hitter_segs=segs0, extra_boxes=[(f"viz_{n}", sz, [0.75, 0.75, 0.78, 1]) for n, sz in sizes.items()])
    pad_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("viz_paddle").id]
    handle_g = pad_geoms[1]
    handle_rgba = m.geom_rgba[handle_g].copy()
    d = mujoco.MjData(m)
    W, H = a.width, a.height
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
    m.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
    m.vis.headlight.diffuse[:] = [0.65, 0.65, 0.65]
    m.vis.quality.shadowsize = 2048
    ren = mujoco.Renderer(m, H, W)
    cams = []
    yaw0 = np.degrees(-np.arctan2(T.R[1, 0], T.R[0, 0]))
    for az, el, dist, look in ((yaw0 + 90 + 8, -6, 2.6, [-1.75, 0.1, 0.15]), (yaw0 + 205, -12, 2.4, [-1.7, 0.2, 0.15])):
        c = mujoco.MjvCamera()
        c.azimuth, c.elevation, c.distance, c.lookat[:] = az, el, dist, to_world(look)
        cams.append(c)
    bm = m.body_mocapid[m.body("viz_ball").id]
    pm = m.body_mocapid[m.body("viz_paddle").id]
    hn = [s[0] for s in segs0]
    bx = m.jnt_qposadr[m.joint("base_x").id]
    f_big, f_small = prc._font(max(13, H // 26)), prc._font(max(11, H // 32))
    frames, sheet_rows, shown = [], [], []
    for k in range(n_show):
        per = {}
        for key in robots:
            tw, names, ticks, rets, waist = runs[key]
            b = rets[k]
            tt = np.array([x[0] for x in ticks])
            jid = np.array([m.jnt_qposadr[m.joint(n).id] if n in [m.joint(i).name for i in range(m.njnt)] else -1 for n in names])
            Ur, Uc, st = natural_scores(tw, names, ticks, b["contact_t"])
            per[key] = dict(b=b, tt=tt, ticks=ticks, jid=jid, Ur=Ur, Uc=Uc, st=st)
            shown.append({"robot": key, "k": k, "speed": b["speed"], "paddle_ms": b["paddle_ms"], "ready_U": Ur, "contact_U": Uc,
                          **{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in st.items()}})
        sheet = []
        for t in np.round(np.arange(a.t0, a.t1 + 1e-9, 0.01), 3):
            cols = []
            for key in robots + ["human"]:
                d.qpos[:] = 0.0
                d.qpos[bx] = 0.0
                for i, nme in enumerate(hn):
                    d.mocap_pos[m.body_mocapid[m.body("hm_" + nme).id]] = [9, 9, -9]
                ball_w, blade_w, Rp = [0, 0, -5], [0, 0, -5], np.eye(3)
                if key == "human":
                    d.qpos[bx] = 40.0  # the robot out of the picture
                    prc.set_person(m, d, "hm_", body_segments(to_w(ref.at(float(t))), "r"), hn)
                else:
                    P = per[key]
                    tc = P["b"]["contact_t"]
                    j = int(np.clip(np.searchsorted(P["tt"], tc + t), 0, len(P["ticks"]) - 1))
                    now, qpos, ball, blade, R, _ = P["ticks"][j]
                    keep = P["jid"] >= 0
                    d.qpos[P["jid"][keep]] = qpos[keep]
                    hide = ball[2] < -0.3 or abs(ball[0]) > 4
                    ball_w = to_world(ball) if not hide else [0, 0, -5]
                    blade_w, Rp = to_world(blade), T.R.T @ R
                d.mocap_pos[bm] = ball_w
                d.mocap_pos[pm] = blade_w
                qq = np.zeros(4)
                mujoco.mju_mat2Quat(qq, Rp.flatten())
                d.mocap_quat[pm] = qq
                for n in sizes:  # run 6: the adapter
                    d.mocap_pos[m.body_mocapid[m.body(f"viz_{n}").id]] = [9, 9, -9]
                m.geom_rgba[handle_g] = handle_rgba
                if key in adapt:
                    if mnt.adapter_needed(runs[key][0].cfg) or mnt.grip_of(runs[key][0].cfg) == "sleeve":
                        m.geom_rgba[handle_g][3] = 0.0  # (run 8: the tube leaves the handle visible)
                    for p in adapt[key]:
                        mid = m.body_mocapid[m.body(f"viz_{p.name}").id]
                        d.mocap_pos[mid] = np.asarray(blade_w) + Rp @ p.centre
                        mujoco.mju_mat2Quat(qq, (Rp @ p.R).flatten())
                        d.mocap_quat[mid] = qq.copy()
                mujoco.mj_forward(m, d)
                panes = []
                for c in cams:
                    ren.update_scene(d, camera=c)
                    panes.append(ren.render().copy())
                cols.append(np.concatenate(panes, axis=0))
            img = Image.fromarray(np.concatenate(cols, axis=1))
            dr = ImageDraw.Draw(img)
            bar = 2 * (H // 14)
            dr.rectangle([0, 0, img.width, bar], fill=(0, 0, 0))
            cap_txt = f"cap {a.cap} rad/s (twin parameter; robot profile 0.3)" if a.cap > 0.3 else "cap 0.3 rad/s (robot profile)"
            dr.text((8, 3), f"G2 twin  |  {cap_txt}  |  return #{k + 1} of each robot, aligned on contact  |  t = {t:+.2f} s  (0.25x)",
                    fill=(255, 255, 255), font=f_big)
            for i, (key, lab) in enumerate([(k, {"before": a.before_label, "after": a.after_label}[k]) for k in robots]):
                P = per[key]
                dr.text((i * W + 8, bar // 2 + 3), f"{lab}: U ready {P['Ur']:.2f} / contact {P['Uc']:.2f}, "
                        f"turn {P['st'].get('trunk_turn', 0):.0f} deg", fill=(255, 230, 140), font=f_small)
            dr.text((len(robots) * W + 8, bar // 2 + 3), "human reference (published joint angles)", fill=(160, 220, 255), font=f_small)
            dr.text((8, img.height - 18), "top: side view   bottom: behind the robot", fill=(255, 255, 255), font=f_small)
            frames.append(img)
            if any(abs(t - s) < 1e-6 for s in (-0.3, 0.0, 0.2)):
                sheet.append(img)
        frames += [frames[-1]] * int(a.fps * 0.6)
        sheet_rows.append(sheet)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mp4, gif = prc.write(frames, out, a.fps, a.gif_width, a.gif_fps)
    # contact sheet: per shown pair, backswing (-0.3 s) / contact / follow-through (+0.2 s), scaled down
    rows = []
    for sheet in sheet_rows:
        ims = [im.resize((im.width // 2, im.height // 2)) for im in sheet]
        rows.append(np.concatenate([np.asarray(i) for i in ims], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(out.parent / (out.name + "_sheet.jpg"), quality=85)
    info = {"args": vars(a), "shown": shown,
            "faults": {k: runs[k][0].robot.health() for k in runs}, "robots": robots,
            "waist": {k: (runs[k][4].summary() if runs[k][4] is not None else None) for k in runs}}
    (out.parent / (out.name + ".json")).write_text(json.dumps(info, indent=1, default=float))
    print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.2f} MB), {gif} ({gif.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
