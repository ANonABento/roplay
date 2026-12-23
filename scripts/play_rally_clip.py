"""Render real twin rallies as MP4 + GIF: the G2, the table, the ball (with its trail) and the paddle, from two
cameras (side view | behind the robot), captioned with cap / shot / outcome / paddle speed. Twin only.

The rally runs exactly as in scripts/rally_eval.py (nothing is staged): every tick records the robot's joints, the
ball and the blade; afterwards a few balls are picked (returns and a miss) and replayed in a viewing-only MuJoCo
model (the G2 + table, net, ball, paddle as mocap bodies).

    # today's stack (P2 configuration) at a twin cap, gentle feed; 2 returns + 1 miss
    MUJOCO_GL=egl PYTHONPATH=. python scripts/play_rally_clip.py --mode lowcap --cap 1.0 --pick 2r1m --out docs/research/ping_pong_renders_1207/c1.0_gentle
    # P1: block a topspin drive at the robot's own 0.3 rad/s (no override)
    MUJOCO_GL=egl PYTHONPATH=. python scripts/play_rally_clip.py --mode block --pick 2r1m --kind topspin_drive --out .../c0.3_block
    # + the sim v2 articulated hitter and a photo backdrop / crowd
    ... --hitter --backdrop
    # the old demo (rally mode, the 2.5 rad/s planner)
    MUJOCO_GL=egl PYTHONPATH=. python scripts/play_rally_clip.py --mode rally --vel 2.5 --cap 3.6 --out out/ping_pong/rally

Writes <out>.mp4 (H.264 via imageio-ffmpeg), <out>.gif (smaller, fewer frames) and <out>.json (the balls shown).
`--cap` above 0.3 is a twin parameter (vel_override); the robot's profile is never touched.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.rally import ballistics as bl

ROOT = Path(__file__).resolve().parents[1]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
READY_P2 = ROOT / "docs/research/ping_pong_run2_1206/ready_p2_c1.0.json"
DM = ROOT / "data/pingpong/rallies.json"
BACKDROP = (ROOT / "data/robot/g2_2026-11-28/head_color.jpg", ROOT / "data/robot/eyes/cube_20261204_100515/head_color.jpg")


def _font(size):
    for f in (FONT, "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):  # Linux, then macOS
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


# --- the viewing model ---------------------------------------------------------------------------------------
def viz_model(tw, hitter_segs=None, crowd_segs=(), backdrop=None, extra_boxes=()):
    """The G2 + table / net / lines / ball / paddle (mocap). hitter_segs / crowd_segs: roplay.rally.human
    body_segments lists (mocap capsule people, prefixes 'hm_' / 'c<k>_'); backdrop: an image path for two
    textured walls (the robot's own head photo: the run 3 procedural background's real-photo part).
    extra_boxes: (name, size, rgba) mocap boxes parked out of view (run 6: a paddle mount's adapter parts)."""
    from roplay.sim.g2_model import load_model
    from roplay.sim.ping_pong_scene import BLADE, HANDLE

    spec = load_model()
    wb = spec.worldbody
    T = tw.table

    def to_world(p_table):
        p = np.asarray(p_table, float)
        if p.ndim == 2:
            return (p - T.t) @ T.R + np.array([0.0, 0.0, 0.041])
        return T.to_base(p) + np.array([0.0, 0.0, 0.041])

    yaw = np.arctan2(T.R[1, 0], T.R[0, 0])
    q = [np.cos(-yaw / 2), 0, 0, np.sin(-yaw / 2)]

    def box(size, p_table, rgba, quat=q):
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=to_world(p_table), quat=quat, rgba=rgba, contype=0, conaffinity=0)

    box([bl.TABLE_X, bl.TABLE_Y, 0.0125], [0.0, 0.0, -0.0125], [0.05, 0.2, 0.45, 1])
    box([0.004, bl.TABLE_Y + 0.15, bl.NET_H / 2], [0, 0, bl.NET_H / 2], [0.92, 0.92, 0.92, 0.5])
    for x0, y0, sx, sy in ((0, 0.7525, 1.37, 0.01), (0, -0.7525, 1.37, 0.01), (1.36, 0, 0.01, 0.7625), (-1.36, 0, 0.01, 0.7625),
                           (0, 0, 1.37, 0.0015)):
        box([sx, sy, 0.0005], [x0, y0, 0.0006], [1, 1, 1, 1])
    for sx in (-1, 1):  # legs
        for sy in (-1, 1):
            box([0.025, 0.025, 0.37], [sx * 1.15, sy * 0.6, -0.4], [0.15, 0.15, 0.16, 1])
    ball = wb.add_body(name="viz_ball", mocap=True)
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.022, 0, 0], rgba=[1, 0.55, 0.1, 1], contype=0, conaffinity=0)
    pad = wb.add_body(name="viz_paddle", mocap=True)
    pad.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLADE[0] / 2, BLADE[1] / 2, BLADE[2] / 2], rgba=[0.8, 0.05, 0.05, 1],
                 contype=0, conaffinity=0)
    pad.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[HANDLE[0] / 2, HANDLE[1] / 2, HANDLE[2] / 2],
                 pos=[0, -(BLADE[1] + HANDLE[1]) / 2, 0], rgba=[0.55, 0.4, 0.25, 1], contype=0, conaffinity=0)
    for name, size, rgba in extra_boxes:
        wb.add_body(name=name, mocap=True, pos=[9, 9, -9]).add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=np.array(size) / 2, rgba=rgba, contype=0, conaffinity=0)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.62, 0.72], rgb2=[0.12, 0.13, 0.16], width=256, height=256)
    tex = spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.42, 0.42, 0.45], rgb2=[0.36, 0.36, 0.39], width=512, height=512)
    mat = spec.add_material(name="floor_mat", texrepeat=[8, 8])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], material="floor_mat", contype=0, conaffinity=0)
    for prefix, segs in ([("hm_", hitter_segs)] if hitter_segs else []) + [(f"c{k}_", s) for k, s in enumerate(crowd_segs)]:
        for name, kind, a, b, r, c in segs:
            body = wb.add_body(name=prefix + name, mocap=True, pos=[9, 9, -9])
            half = 0.5 * float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
            if kind == "sphere":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], rgba=[*c, 1], contype=0, conaffinity=0)
            else:
                gt = mujoco.mjtGeom.mjGEOM_CYLINDER if kind == "cylinder" else mujoco.mjtGeom.mjGEOM_CAPSULE
                body.add_geom(type=gt, size=[r, max(half, 1e-3), 0], rgba=[*c, 1], contype=0, conaffinity=0)
    if backdrop is not None:
        # the robot's head photos look down at a desk; their top band is the room (glass doors, walls) and the
        # right edge a brick wall: one wall behind the person's end, one along the robot's left (+y)
        walls = []
        for k, (path, box_frac, p_t, n_t, size) in enumerate((
                (backdrop[0], (0.0, 0.0, 1.0, 0.30), [5.2, 0.0, 0.9], [-1.0, 0.0, 0.0], [3.6, 1.35]),
                (backdrop[1], (0.72, 0.0, 1.0, 0.75), [0.3, 3.4, 0.9], [0.0, -1.0, 0.0], [4.4, 1.35]))):
            im = Image.open(path).convert("RGB")
            w0, h0 = im.size
            im = im.crop((int(box_frac[0] * w0), int(box_frac[1] * h0), int(box_frac[2] * w0), int(box_frac[3] * h0)))
            png = Path("/tmp") / f"rally_clip_wall{k}.png"
            im.resize((1024, 384)).transpose(Image.FLIP_TOP_BOTTOM).save(png)
            tx = spec.add_texture(name=f"wall_tex{k}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png))
            mt = spec.add_material(name=f"wall_mat{k}")
            mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tx.name
            n = T.R.T @ np.array(n_t)  # the wall's normal (toward the table), world
            up = np.array([0.0, 0.0, 1.0])
            Rw = np.stack([np.cross(up, n), up, n], axis=1)
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, Rw.flatten())
            pw = to_world(p_t)
            pw[2] = 0.0 + size[1]
            wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[size[0], size[1], 0.05], pos=pw, quat=qq, material=f"wall_mat{k}",
                        contype=0, conaffinity=0)
    m = spec.compile()
    return m, to_world


def set_person(m, d, prefix, segs_now, names):
    from roplay.rally.human import _quat_z_to

    segs = {s[0]: s for s in segs_now}
    for name in names:
        mid = m.body_mocapid[m.body(prefix + name).id]
        s = segs.get(name)
        if s is None:
            d.mocap_pos[mid] = [9, 9, -9]
            continue
        _, kind, a, b, _, _ = s
        d.mocap_pos[mid] = (a + b) / 2
        d.mocap_quat[mid] = [1, 0, 0, 0] if kind == "sphere" else _quat_z_to(b - a)


# --- the rally (as in rally_eval) -----------------------------------------------------------------------------
def setup_lowcap(a):
    """Today's stack, the P2 configuration (rally_eval --mode lowcap --spin-prior dm --ready <P2> --contact
    published --predictor spin, plans at 0.93 of the cap)."""
    import roplay.rally.rally_play as rp
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.swing import FAST_MARGIN, Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin
    from roplay.robot.safety import position_violations

    cap = a.cap
    tw = RallyTwin(seed=a.seed, vel_override=None if cap <= 0.3 + 1e-9 else cap, stand_name="rally_stand", contact="published")
    tw.rally_mode, tw.rally_spread = True, a.spread
    r = tw.rally
    r.spin_prior_kind = "dm"
    q_r = {k: float(v) for k, v in json.loads(Path(a.ready).read_text())["q"].items()}
    if position_violations(r.kin.profile, q_r) or not r.gate.pose(q_r, FAST_MARGIN).ok:
        raise SystemExit("ready pose refused by the gate / position rules")
    r._q_rally_ready = q_r
    if a.lib_ready:  # the swing library (reach map) from this pose; the arm waits at --ready (rally_eval --lib-ready)
        q_l = {k: float(v) for k, v in json.loads(Path(a.lib_ready).read_text())["q"].items()}
        r.swing_lib = SwingLibrary.build_or_load(r, q_l)
    else:
        r.swing_lib = SwingLibrary.build_or_load(r, rp.ready_pose(r))
    r.predictor, r.ball_prm = "spin", tw.scene.air
    LowCapStroke(r).install()
    if a.shots == "dm":
        sys.path.insert(0, str(ROOT / "scripts"))
        from rally_eval import dm_shot_at

        from roplay.rally.shot_data import load_dm_shots

        rows = load_dm_shots(str(DM))
        rows = [rows[i] for i in np.random.default_rng(a.seed).permutation(len(rows))]
        rng = np.random.default_rng(a.seed + 100)
        gentle = tw.human.shot_at
        tw.human.shot_at = lambda t: dm_shot_at(t, rng, rows, tw.human.prm) or gentle(t)
    lim = Limits(0.93 * cap, 25.0, 600.0)
    return tw, lambda: rp.play_rally(r, lim, max_hits=8)


def setup_eval(a):
    """12-16 (pp6-twinreal): the twin exactly as `scripts/rally_eval.py` builds it for a scorecard cell (any of its
    options, e.g. the robot-realistic rows of scripts/rally_scorecard_real.sh), via its `_setup_only` hook: the same
    planner, arm, eye, view, placement and grip as the numbers the clip is shown next to."""
    import shlex

    import roplay.rally.rally_play as rp

    sys.path.insert(0, str(ROOT / "scripts"))
    import rally_eval

    got = {}
    saved, rally_eval.main_lowcap = rally_eval.main_lowcap, got.update
    argv = sys.argv
    try:
        sys.argv = ["rally_eval.py", "--mode", "lowcap", "--cap", str(a.cap), "--shots", a.shots,
                    "--seeds", str(a.seed)] + shlex.split(a.eval_args)
        rally_eval.main()
    finally:
        sys.argv, rally_eval.main_lowcap = argv, saved
    got["_setup_only"] = True
    built = rally_eval.one_seed_lowcap((a.seed, got))
    tw, lim = built["tw"], built["lim"]
    return tw, lambda: rp.play_rally(tw.rally, lim, max_hits=got.get("max_hits") or 8)


def setup_block(a):
    """P1: block the called zone's drive at the robot's own 0.3 rad/s (rally_eval --mode block --contact published;
    the profile's cap, no override)."""
    from roplay.rally.block import BlockGame
    from roplay.rally.sim_launcher import ATTACK
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=a.seed, stand_name="twin_stand", contact="published", shots=ATTACK)
    r = tw.rally
    r.predictor, r.ball_prm = "spin", tw.scene.air
    game = BlockGame(r, prm=tw.scene.air, seed=a.seed)
    zones = ["middle", "forehand", "backhand"]
    k = {"n": 0}

    def play():
        z = zones[k["n"] % 3]
        k["n"] += 1
        return game.play(z)

    return tw, play


def setup_rally(a):
    import roplay.rally.rally_play as rp
    from roplay.rally.swing import Limits
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=a.seed, vel_override=a.cap, stand_name="rally_stand")
    tw.rally_mode, tw.rally_spread = True, a.spread
    lim = Limits(a.vel, 25.0, 600.0)
    return tw, lambda: rp.play_rally(tw.rally, lim, max_hits=10)


def record(tw, play, n_balls, max_rallies):
    """Play until n_balls incoming balls; per tick: (t, hinge qpos, ball, blade, blade_R, n_truths)."""
    m = tw.robot.m
    hinges = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(i).name]
    names = [m.joint(i).name for i in hinges]
    adr = np.array([m.jnt_qposadr[i] for i in hinges])
    ticks, ends = [], {}
    r = tw.rally
    orig = r.on_tick

    def hook(now):
        orig(now)
        ticks.append((now, tw.robot.d.qpos[adr].copy(), tw.scene.ball_pos().copy(), tw.blade.copy(), tw.blade_R.copy(), len(tw.truths)))

    r.on_tick = hook
    from roplay.rally.metrics import ball_rows

    k = 0
    while len(ball_rows(tw.truths)) < n_balls and k < max_rallies:
        rec = play()
        k += 1
        if tw.truths:
            ends[len(tw.truths) - 1] = (rec.outcome, (rec.notes or "")[:80])
        print(f"rally/point {k}: {rec.outcome} ({rec.notes[:60]}), balls so far {len(ball_rows(tw.truths))}", flush=True)
    r.on_tick = orig
    return names, ticks, ends


def balls_of(tw, ticks, ends):
    """One entry per incoming ball: launch time, outcome, contact time / paddle speed, when to cut."""
    tt = np.array([x[0] for x in ticks])
    nt = np.array([x[5] for x in ticks])
    out = []
    for i, tr in enumerate(tw.truths):
        s = tr.shot
        if s is None or s.kind in ("net", "long"):
            continue
        k0 = int(np.searchsorted(nt, i + 1))
        if k0 >= len(tt):
            continue
        t0 = float(tt[k0])
        hit = tr.paddle_contact is not None
        back = [t for t, g, x in tr.touch_x if g == "table_top" and hit and t > tr.contact_t and x > 0]
        ret = bool(back)
        t_next = float(tt[np.searchsorted(nt, i + 2)]) if np.searchsorted(nt, i + 2) < len(tt) else float(tt[-1])
        t_end = min(back[0] + 0.25, t_next - 0.05) if ret else min(t0 + 1.45, t_next - 0.05)
        out.append({"truth": i, "kind": s.kind, "speed": round(float(np.linalg.norm(s.vel)), 2),
                    "spin": round(float(np.linalg.norm(s.spin)) if s.spin is not None else 0.0, 1),
                    "t_launch": t0, "t_end": t_end, "touched": hit, "returned": ret,
                    "paddle_ms": round(tr.paddle_speed, 2) if hit else None, "contact_t": tr.contact_t if hit else None,
                    "paddle_peak": round(float(tr.paddle_peak), 2), "end": ends.get(i)})
    return out


def pick(balls, spec: str, kind=None, prefer_miss_swing=True):
    """'2r1m': two returned + one not returned (chronological); `kind` restricts the returned ones."""
    nr = int(spec.split("r")[0])
    nm = int(spec.split("r")[1].rstrip("m") or 0)
    rets = [b for b in balls if b["returned"] and (kind is None or b["kind"] == kind)]
    miss = [b for b in balls if not b["returned"] and (kind is None or b["kind"] == kind)] or [b for b in balls if not b["returned"]]
    if prefer_miss_swing:  # a visible attempt reads better than "no swing"
        miss = sorted(miss, key=lambda b: ("swung and missed" not in ((b["end"] or ("", ""))[1] or ""), not b["touched"]))
    sel = rets[:nr] + miss[:nm]
    return sorted(sel, key=lambda b: b["t_launch"])


def outcome_text(b):
    if b["returned"]:
        return "RETURNED"
    end = (b["end"] or ("", ""))[1] or ""
    how = (b["end"] or ("", ""))[0] or ""
    if how.startswith("human_missed"):  # 12-16: the person's own shot went out: not the robot's miss
        return f"the person's ball went out ({end[:20]}): nothing to return"
    if how.startswith("timeout"):
        return "no ball came"
    if b["touched"]:
        return "touched, not returned (net or wide)"
    if "swung and missed" in end:
        return "MISSED (swung and missed)"
    if "no swing" in end:
        return "MISSED (no swing: " + end.split("no swing: ")[1][:38] + ")"
    if "too fast" in end:
        return "held (ball too fast for the profile rule)"
    return "MISSED" + (f" ({end[:40]})" if end else "")


# --- render ----------------------------------------------------------------------------------------------------
def render(tw, names, ticks, sel, a, label):
    from roplay.rally.human import Style, body_segments, synth_stroke

    hitter = None
    crowd = []
    if a.hitter:
        rng = np.random.default_rng(a.seed + 7)
        style = Style.sample(rng)
        clips = []
        for i, tr in enumerate(tw.truths):
            s = tr.shot
            if s is None:
                continue
            tt = [x[0] for x in ticks if x[5] >= i + 1]
            if not tt:
                continue
            w = np.zeros(3) if s.spin is None else np.asarray(s.spin, float)
            clips.append((tt[0], synth_stroke(np.asarray(s.start, float), np.asarray(s.vel, float), w, style, rng)))
        hitter = clips
        if a.backdrop:
            for k in range(3):
                st = Style.sample(rng)
                off = np.array([rng.uniform(2.6, 3.6), rng.choice([-1, 1]) * rng.uniform(1.6, 2.6), 0.0])
                cl = synth_stroke(np.array([1.5, 0.0, 0.3]) + off, np.array([-5.0, 0.0, 1.0]), np.zeros(3), st, rng)
                crowd.append((cl, float(rng.uniform(0, 1.2)), tuple(rng.uniform(0, 1, 3))))
    to_w = None

    def segs_world(clip, t, **kw):
        jt = clip.at(t)
        return body_segments(to_w(jt), clip.hand, **kw)

    # a provisional to_world for the segment templates (the table frame is the same in the final model)
    from roplay.sim.g2_model import load_model  # noqa: F401  (warm the cache)

    T = tw.table
    to_w = lambda p: (np.asarray(p, float) - T.t) @ T.R + np.array([0.0, 0.0, 0.041])  # noqa: E731
    hs = segs_world(hitter[0][1], 0.0) if hitter else None
    cs = [segs_world(cl, 0.0, shirt=sh) for cl, _, sh in crowd]
    m, to_world = viz_model(tw, hitter_segs=hs, crowd_segs=cs, backdrop=BACKDROP if a.backdrop else None)
    d = mujoco.MjData(m)
    W, H = a.width, a.height
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
    m.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
    m.vis.headlight.diffuse[:] = [0.65, 0.65, 0.65]
    m.vis.quality.shadowsize = 2048
    ren = mujoco.Renderer(m, H, W)
    cams = []
    # side view (the swing in profile; from the robot's right, +y looks across) and behind the robot (the player's view)
    yaw0 = np.degrees(-np.arctan2(T.R[1, 0], T.R[0, 0]))
    for az, el, dist, look in ((yaw0 + 90 + a.side_az, -9, a.side_dist, [-0.75, 0.0, 0.2]),
                               (yaw0 + a.behind_az, -15, a.behind_dist, [-0.65, -0.25, 0.28])):
        c = mujoco.MjvCamera()
        c.azimuth, c.elevation, c.distance, c.lookat[:] = az, el, dist, to_world(look)
        cams.append(c)
    bm = m.body_mocapid[m.body("viz_ball").id]
    pm = m.body_mocapid[m.body("viz_paddle").id]
    jid = []
    for n in names:
        try:
            jid.append(m.jnt_qposadr[m.joint(n).id])
        except KeyError:
            jid.append(-1)
    jid = np.array(jid)
    keep = jid >= 0
    tt = np.array([x[0] for x in ticks])
    hn = [s[0] for s in hs] if hs else []
    cn = [[s[0] for s in c] for c in cs]
    f_big, f_small = _font(max(14, H // 22)), _font(max(12, H // 28))
    frames = []
    TRAIL = int(a.trail / 0.01)
    for b in sel:
        t0 = b["t_launch"] - a.lead
        k0, k1 = int(np.searchsorted(tt, t0)), int(np.searchsorted(tt, b["t_end"]))
        cap_txt = f"cap {a.cap} rad/s" + (" (robot's own profile)" if a.cap <= 0.3 + 1e-9 else " (twin parameter; robot profile 0.3)")
        if a.mode == "eval":  # 12-16: the rally's operator-only cap on the robot (play_rally_robot.py, measured stops)
            cap_txt = f"arm cap {a.cap} rad/s (the robot's rally setting)"
        shot = {"aimed": "gentle feed", "topspin_drive": "topspin drive", "fast_drive": "fast drive"}.get(b["kind"], b["kind"].replace("_", " "))
        if b["kind"].startswith("dm_"):
            shot = "DeepMind human shot (" + b["kind"][3:] + ")"
        for k in range(k0, k1, a.every):
            now, qpos, ball, blade, R, _ = ticks[k]
            d.qpos[jid[keep]] = qpos[keep]
            hide = ball[2] < -0.3 or abs(ball[0]) > 4
            d.mocap_pos[bm] = to_world(ball) if not hide else [0, 0, -5]
            d.mocap_pos[pm] = to_world(blade)
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, (T.R.T @ R).flatten())
            d.mocap_quat[pm] = qq
            if hitter:
                cur = [c for c in hitter if c[0] <= now + 0.5] or hitter[:1]
                tl, cl = cur[-1]
                set_person(m, d, "hm_", segs_world(cl, now - tl), hn)
                for j, (cl2, ph, sh) in enumerate(crowd):
                    set_person(m, d, f"c{j}_", segs_world(cl2, ((now + ph) % 1.6) - 0.9, shirt=sh), cn[j])
            mujoco.mj_forward(m, d)
            trail = [to_world(x[2]) for x in ticks[max(0, k - TRAIL):k + 1] if x[2][2] > -0.3 and abs(x[2][0]) < 4]
            btrail = [to_world(x[3]) for x in ticks[max(0, k - TRAIL):k + 1]]
            panes = []
            for c in cams:
                ren.update_scene(d, camera=c)
                sc = ren.scene
                for j, p in enumerate(trail):
                    if sc.ngeom >= sc.maxgeom:
                        break
                    al = 0.15 + 0.75 * j / max(1, len(trail))
                    mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.007, 0, 0]), p,
                                        np.eye(3).flatten(), np.array([1, 0.75, 0.2, al], np.float32))
                    sc.ngeom += 1
                for j, p in enumerate(btrail[::2]):
                    if sc.ngeom >= sc.maxgeom:
                        break
                    mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.004, 0, 0]), p,
                                        np.eye(3).flatten(), np.array([0.3, 0.9, 1.0, 0.6], np.float32))
                    sc.ngeom += 1
                panes.append(ren.render().copy())
            img = Image.fromarray(np.concatenate(panes, axis=1))
            dr = ImageDraw.Draw(img)
            bar = H // 9
            dr.rectangle([0, 0, img.width, bar], fill=(0, 0, 0))
            ps = ((f"paddle {b['paddle_ms']:.2f} m/s at contact" + (" (held still: a block)" if b["paddle_ms"] < 0.05 else ""))
                  if b["paddle_ms"] is not None else f"paddle peak {b['paddle_peak']:.2f} m/s, no contact")
            col = (120, 255, 120) if b["returned"] else (255, 140, 120)
            dr.text((10, 4), f"G2 twin  |  {cap_txt}  |  {shot}, {b['speed']:.1f} m/s" + (f", spin {b['spin']:.0f} rad/s" if b["spin"] else ""),
                    fill=(255, 255, 255), font=f_big)
            dr.text((10, 4 + bar // 2), f"{outcome_text(b)}  |  {ps}", fill=col, font=f_big)
            dr.text((img.width - 10, 4 + bar // 2), f"t = {now - b['t_launch']:+.2f} s   {a.speed_label}", fill=(200, 200, 200),
                    font=f_small, anchor="ra")
            low = 0
            if label and a.mode == "eval":  # 12-16: the settings line gets its own strip under the views
                low = 24
                img2 = Image.new("RGB", (img.width, img.height + low), (0, 0, 0))
                img2.paste(img, (0, 0))
                img, dr = img2, ImageDraw.Draw(img2)
                dr.text((img.width // 2, H + low // 2), label, fill=(255, 255, 255), font=f_small, anchor="mm")
            dr.text((8, H - 22), "side view", fill=(255, 255, 255), font=f_small)
            dr.text((W + 8, H - 22), "behind the robot", fill=(255, 255, 255), font=f_small)
            if label and not low:
                dr.text((img.width - 8, H - 22), label, fill=(255, 255, 255), font=f_small, anchor="ra")
            if a.banner:  # 12-16: a clip shown next to real footage says what it is on every frame
                hb = bar // 2 + 6
                dr.rectangle([0, bar, img.width, bar + hb], fill=(255, 210, 0))
                dr.text((img.width // 2, bar + hb // 2), a.banner, fill=(0, 0, 0), font=f_big, anchor="mm")
            frames.append(img)
        frames += [frames[-1]] * int(a.fps * 0.4)  # a short hold on the last frame of each ball
    return frames


def write(frames, out: Path, fps: int, gif_w: int, gif_fps: int):
    try:
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:  # a venv without it: $FFMPEG or the system's
        import os
        import shutil

        ff = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
        if not ff:
            raise SystemExit("no ffmpeg: pip install imageio-ffmpeg or set FFMPEG")
    W, H = frames[0].size
    W2, H2 = W - W % 2, H - H % 2
    mp4 = out.parent / (out.name + ".mp4")
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W2}x{H2}", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                          str(mp4)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.asarray(f.crop((0, 0, W2, H2)), np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    gif = out.parent / (out.name + ".gif")
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];"
                    f"[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", str(gif)], check=True)
    return mp4, gif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lowcap", "block", "rally", "eval"], default="lowcap",
                    help="eval (12-16): the twin as rally_eval builds it from --eval-args (a scorecard cell)")
    ap.add_argument("--eval-args", default="", help="--mode eval: rally_eval options (one string); --cap / --shots / --seed come from here")
    ap.add_argument("--banner", default=None, help="a yellow band on every frame (default with --mode eval: says it is a simulation)")
    ap.add_argument("--cap", type=float, default=1.0, help="twin cap rad/s (lowcap; 0.3 = the profile, no override). block: always 0.3")
    ap.add_argument("--vel", type=float, default=2.5, help="rally mode: the old planner's speed limit")
    ap.add_argument("--shots", choices=["gentle", "dm"], default="gentle")
    ap.add_argument("--spread", type=float, default=0.15)
    ap.add_argument("--ready", default=str(READY_P2))
    ap.add_argument("--lib-ready", default=None, help="build the swing library from this ready-pose JSON (per-cap ready poses)")
    ap.add_argument("--tag", default="", help="extra caption text (e.g. 'per-cap ready pose')")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--balls", type=int, default=12, help="incoming balls to play (then pick)")
    ap.add_argument("--pick", default="2r1m", help="<n>r<m>m: n returned + m not returned")
    ap.add_argument("--kind", default=None, help="only returned balls of this shot kind (e.g. topspin_drive)")
    ap.add_argument("--hitter", action="store_true", help="the sim v2 procedural hitter swings each of the person's shots")
    ap.add_argument("--backdrop", action="store_true", help="with --hitter: photo walls (the robot's head photo) and a small crowd")
    ap.add_argument("--side-az", type=float, default=0.0, help="deg added to the side camera's azimuth")
    ap.add_argument("--side-dist", type=float, default=2.7)
    ap.add_argument("--behind-az", type=float, default=30.0, help="deg: + / - swings the behind-the-robot camera to a shoulder")
    ap.add_argument("--behind-dist", type=float, default=2.3)
    ap.add_argument("--width", type=int, default=640, help="per camera")
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--every", type=int, default=1, help="render every n-th 10 ms tick")
    ap.add_argument("--fps", type=int, default=40, help="MP4 frame rate (every=1, fps=40: 0.4x speed)")
    ap.add_argument("--gif-width", type=int, default=720)
    ap.add_argument("--gif-fps", type=int, default=12)
    ap.add_argument("--lead", type=float, default=0.25, help="s shown before the person's hit")
    ap.add_argument("--trail", type=float, default=0.3, help="s of ball / blade trail")
    ap.add_argument("--out", default="out/ping_pong/rally_clip")
    a = ap.parse_args()
    if a.mode == "block":
        a.cap = 0.3
    speed = 100.0 / a.every / a.fps
    a.speed_label = "real time" if abs(speed - 1) < 0.05 else f"{1 / speed:.1f}x slow motion" if speed > 1 else f"{1 / speed:.1f}x"
    a.speed_label = f"{1 / speed:.2f}x speed" if speed > 1 else a.speed_label
    if a.banner is None and a.mode == "eval":
        a.banner = "SIMULATION (MuJoCo twin of the G2), not robot footage"
    tw, play = {"lowcap": setup_lowcap, "block": setup_block, "rally": setup_rally, "eval": setup_eval}[a.mode](a)
    names, ticks, ends = record(tw, play, a.balls, 4 * a.balls)
    balls = balls_of(tw, ticks, ends)
    sel = pick(balls, a.pick, a.kind)
    print("balls:", [(b["kind"], b["returned"], b["touched"], b["paddle_ms"]) for b in balls])
    print("picked:", [(b["truth"], b["kind"], outcome_text(b)) for b in sel])
    if not sel:
        print("nothing to show")
        return
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    label = f"seed {a.seed}" + (", sim v2 hitter" if a.hitter else "") + (f", {a.tag}" if a.tag else "")
    frames = render(tw, names, ticks, sel, a, label)
    mp4, gif = write(frames, out, a.fps, a.gif_width, a.gif_fps)
    # a contact frame of each ball for the sheet (the frame nearest its contact, or the closest pass)
    info = {"args": {k: v for k, v in vars(a).items()}, "balls_played": len(balls),
            "returned_of_played": sum(b["returned"] for b in balls), "shown": sel, "frames": len(frames),
            "mp4_bytes": mp4.stat().st_size, "gif_bytes": gif.stat().st_size, "faults": tw.robot.health(),
            "min_table_clear_m": round(tw.min_table_clear, 3)}
    (out.parent / (out.name + ".json")).write_text(json.dumps(info, indent=1, default=str))
    print(f"{len(frames)} frames -> {mp4} ({mp4.stat().st_size / 1e6:.1f} MB), {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
