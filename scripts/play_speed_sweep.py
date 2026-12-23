"""Ping pong Phase 1: how often can the G2's right arm block / return a gentle ball, per arm limit?

Answers handoff item 1 (docs/handoffs/ping_pong.md) with data, before anything is built. Twin only;
nothing here touches the robot or the profile's `control:` caps -- the speeds swept are parameters.

Model (an upper bound on what a real stack would get; every simplification makes the arm look
*better* except the last, noted in docs/research/ping_pong.md):
  - ball: point mass, gravity + quadratic drag, table bounce Kz/Kxy randomised per shot;
  - shots: gentle-to-medium hits from the human's end, 4.5-6.0 m/s (with drag, slower balls don't
    reach the robot's half), bouncing anywhere on it;
  - perception: 30 Hz head stereo (what the G2 publishes), random frame phase, a fixed
    decode + detect + EKF + plan latency; the predictor is perfect once it commits
      hit  = commits 4 frames after the human's hit (tracks the ball from their paddle),
      net  = commits 4 frames after the ball crosses the net (stereo is noisy at 2.5-3 m),
      post = commits 2 frames after the bounce (spin-robust; what the spec's spin proxy needs);
  - arm: the real G2 right arm in the twin, torso / waist / head locked, ArmIK's safety limits and
    collision gaps; rest-to-rest jerk-limited move per joint (time = slowest joint) + a lag;
    paddle = blade centre 0.12 m out along the gripper's approach axis, face normal = tool x,
    roll about the normal free;
  - block = the paddle face is at some point of the post-bounce path in time, a vertical face
    turned toward the ball;
    return = same, with a face angle + forward push whose rebound (e=0.8, tangential 0.7, in the
    paddle's frame) clears the net and lands on the human's half; the push must be within
    0.6 m x the joint speed cap, and no time is charged to build it up (optimistic);
  - safety: paddle centre >= 0.20 m above the table while over it (spec's 0.12 m on the lowest
    blade corner + ~0.08 m half-blade), >= 0.10 m above table height past the end.
  - the ball may hit up to 5 cm off the blade centre; the block face is the ready face when the
    ball comes within 35 deg of straight on, else a vertical face turned to it; the return face
    is the one nearest the ready face that lands the ball;
  - conservative: the arm starts from rest at the commit (no early coarse move, no replanning).

    .venv/bin/python scripts/play_speed_sweep.py --shots 60 --out out/ping_pong/sweep.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import mink
import mujoco
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.embodiment.profile import load_profile
from roplay.motion.ik import ArmIK
from roplay.robot.safety import position_violations
from roplay.sim.g2_model import load_model

# --- table frame (spec section 2): origin = table centre at playing height, +x robot -> human ----
TABLE_X, TABLE_Y, TABLE_H, NET_H = 1.37, 0.7625, 0.76, 0.1525
ROBOT_X = -1.72  # base_link 0.35 m behind the robot's table end
BALL_R, BALL_M = 0.020, 0.0027
DRAG_K = 0.5 * 1.225 * 0.47 * math.pi * BALL_R**2 / BALL_M  # a_drag = -K |v| v
G = 9.81
PADDLE_OUT = 0.12  # blade centre beyond the gripper tcp, along tool z (handle in the fingers)
CLEAR_OVER, CLEAR_PAST = 0.20, 0.10
PADDLE_E, PADDLE_T = 0.80, 0.70
FRAME_DT = 1.0 / 30.0
OFF_CENTRE = 0.05  # m: a hit this far from the blade centre still counts (blade 155 mm)

# ------------------------------------------------------------------------------------- ball ---


def fly(p, v, t_end, dt=0.001, kz=0.88, kxy=0.80, stop_after_bounces=2):
    """Integrate a ball; returns (times, positions, velocities, bounce_indices). Table bounces only
    over the table; stops when the ball falls below the table top - 0.3 m or after N bounces."""
    p, v = np.array(p, float), np.array(v, float)
    ts, ps, vs, bounces = [0.0], [p.copy()], [v.copy()], []
    t = 0.0
    while t < t_end:
        a = np.array([0, 0, -G]) - DRAG_K * np.linalg.norm(v) * v
        v = v + a * dt
        p = p + v * dt
        t += dt
        if p[2] < BALL_R and v[2] < 0 and abs(p[0]) <= TABLE_X and abs(p[1]) <= TABLE_Y:
            p[2] = BALL_R
            v = np.array([v[0] * kxy, v[1] * kxy, -v[2] * kz])
            bounces.append(len(ts))
        ts.append(t), ps.append(p.copy()), vs.append(v.copy())
        if p[2] < -0.3 or len(bounces) >= stop_after_bounces:
            break
    return np.array(ts), np.array(ps), np.array(vs), bounces


def lands_on_human_half(p, v):
    """Rebound check: clears the net (with 2 cm) and first touches the table on x in [0.05, 1.37]."""
    ts, ps, _, b = fly(p, v, 2.0, dt=0.002, stop_after_bounces=1)
    cross = np.where((ps[:-1, 0] < 0) & (ps[1:, 0] >= 0))[0]
    if not len(cross) or ps[cross[0], 2] < NET_H + BALL_R + 0.02:
        return False, None
    if not b:
        return False, None
    land = ps[b[0]]
    return bool(0.05 <= land[0] <= TABLE_X and abs(land[1]) <= TABLE_Y), land


def make_shot(rng):
    """A gentle hit from the human's end that bounces once on the robot's half."""
    for _ in range(5000):
        start = np.array([rng.uniform(1.4, 1.8), rng.uniform(-0.5, 0.5), rng.uniform(0.15, 0.35)])
        bounce = np.array([rng.uniform(-1.20, -0.40), rng.uniform(-0.65, 0.65), BALL_R])
        speed = rng.uniform(4.5, 6.0)  # below ~4.5 m/s a ball from the far end doesn't reach this half
        d = bounce[:2] - start[:2]
        horiz = d / np.linalg.norm(d)
        kz, kxy = rng.uniform(0.80, 0.90), rng.uniform(0.75, 0.85)
        lo, hi = -0.6, 0.75  # elevation (rad, < 45 deg: range grows with it): bisect on the bounce
        for _ in range(40):
            el = 0.5 * (lo + hi)
            v0 = speed * np.array([horiz[0] * math.cos(el), horiz[1] * math.cos(el), math.sin(el)])
            ts, ps, vs, b = fly(start, v0, 1.5, dt=0.002, kz=kz, kxy=kxy, stop_after_bounces=1)
            if not b:
                hi = el
                continue
            # project the landing on the shot line: too short -> aim higher
            if np.dot(ps[b[0], :2] - start[:2], horiz) < np.linalg.norm(d):
                lo = el
            else:
                hi = el
        ts, ps, vs, b = fly(start, v0, 3.0, kz=kz, kxy=kxy)
        if not b or np.linalg.norm(ps[b[0], :2] - bounce[:2]) > 0.03:
            continue
        cross = np.where((ps[:-1, 0] > 0) & (ps[1:, 0] <= 0))[0]
        if not len(cross) or ps[cross[0], 2] < NET_H + BALL_R + 0.02:
            continue  # into the net: the human's miss, not a robot test
        return dict(start=start, v0=v0, kz=kz, kxy=kxy, speed=speed, ts=ts, ps=ps, vs=vs, bounce=b[0],
                    t_net=float(ts[cross[0]]))
    raise RuntimeError("no shot")


# --------------------------------------------------------------------------------- arm model ---


def move_time(d, v, a, j):
    """Minimum rest-to-rest time for distance d under velocity / acceleration / jerk limits."""
    d = abs(d)
    if d < 1e-9:
        return 0.0

    def dist_for_peak(vp):
        ap = min(a, math.sqrt(vp * j))
        return vp * (vp / ap + ap / j), ap

    dmin, ap = dist_for_peak(v)
    if d >= dmin:
        return d / v + v / ap + ap / j
    lo, hi = 0.0, v
    for _ in range(60):
        vp = 0.5 * (lo + hi)
        if dist_for_peak(vp)[0] < d:
            lo = vp
        else:
            hi = vp
    vp = 0.5 * (lo + hi)
    ap = min(a, math.sqrt(vp * j))
    return 2 * (vp / ap + ap / j)


class Paddle:
    """Right-arm IK for the paddle: blade centre to a point, face normal to a direction."""

    def __init__(self):
        spec = load_model()
        tcp = spec.site("right_tool_tcp")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array(tcp.quat, float))
        body = spec.body("gripper_r_base_link")
        body.add_site(name="paddle", pos=np.array(tcp.pos) + R.reshape(3, 3)[:, 2] * PADDLE_OUT,
                      quat=np.array(tcp.quat, float))
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.profile = load_profile("agibot_g2_omnipicker")
        self.ik = ArmIK(self.profile, self.m, "right")
        self.ik.sync(self.d.qpos)
        self.q0_full = self.ik.cfg.q.copy()
        self.pos_task = mink.FrameTask("paddle", "site", position_cost=1.0, orientation_cost=0.0, lm_damping=1.0)
        self.align = mink.AxisAlignTask("paddle", "site", axis=(1.0, 0.0, 0.0), cost=0.5)

    def table_to_world(self, p_t, y_off):
        return np.array([p_t[0] - ROBOT_X, p_t[1] - y_off, p_t[2] + TABLE_H])

    def solve(self, pos_w, normal_w, seed):
        ik = self.ik
        ik.cfg.update(self.q0_full)
        ik.set_joints(seed)
        self.pos_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.identity(), pos_w))
        self.align.set_target(normal_w)
        post = ik.cfg.q.copy()
        ik.posture.set_target(post)
        tasks = [self.pos_task, self.align, ik.posture]
        limits = ik.limits + ik._collision_limit(())
        cons = [ik.freeze]
        dt = 0.05
        for it in range(250):
            v = mink.solve_ik(ik.cfg, tasks, dt, "daqp", damping=1e-3, limits=limits, constraints=cons)
            step = v * dt
            big = np.abs(step).max()
            if big > 0.2:
                step *= 0.2 / big
            ik.cfg.integrate_inplace(step / dt, dt)
            if big < 1e-4:
                break
        T = ik.cfg.get_transform_frame_to_world("paddle", "site")
        pe = float(np.linalg.norm(T.translation() - pos_w))
        n_now = T.rotation().as_matrix()[:, 0]
        ae = math.degrees(math.acos(np.clip(np.dot(n_now, normal_w / np.linalg.norm(normal_w)), -1, 1)))
        q = ik.arm_q()
        ok = pe < 0.01 and ae < 5.0 and not position_violations(self.profile, q) and ik.min_gap(()) > 0.01
        return ok, q, pe, ae


# ------------------------------------------------------------------------------------ sweep ---


PUSHES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)  # paddle speed along its normal at contact, m/s
LEVER = 0.6  # m: paddle speed per rad/s of the fastest joint (shoulder-to-blade, rough)


def _normals():
    out = []
    for pitch, yaw in itertools.product(range(-30, 50, 5), range(-30, 35, 5)):
        pr, yw = math.radians(pitch), math.radians(yaw)
        out.append([math.cos(pr) * math.cos(yw), math.cos(pr) * math.sin(yw), math.sin(pr)])
    return np.array(out)


NORMALS = _normals()


def landings(p, V, dt=0.003):
    """Batched rebound flights from one point: (ok mask, landing xy) per velocity row.
    ok = clears the net by 2 cm and first lands on the human's half."""
    n = len(V)
    P = np.repeat(p[None, :].astype(float), n, 0)
    V = V.astype(float).copy()
    cleared = np.zeros(n, bool)
    alive = np.ones(n, bool)
    land = np.full((n, 2), np.nan)
    for _ in range(int(2.0 / dt)):
        sp = np.linalg.norm(V, axis=1, keepdims=True)
        V = V + (np.array([0, 0, -G]) - DRAG_K * sp * V) * dt
        P_new = P + V * dt
        crossing = alive & (P[:, 0] < 0) & (P_new[:, 0] >= 0)
        cleared |= crossing & (P_new[:, 2] >= NET_H + BALL_R + 0.02)
        alive &= ~(crossing & (P_new[:, 2] < NET_H + BALL_R + 0.02))  # into the net
        down = alive & (P_new[:, 2] <= BALL_R)
        land[down] = P_new[down, :2]
        alive &= ~down
        P = P_new
        if not alive.any():
            break
    ok = cleared & ~np.isnan(land[:, 0]) & (land[:, 0] >= 0.05) & (land[:, 0] <= TABLE_X) & (np.abs(land[:, 1]) <= TABLE_Y)
    return ok, land


def best_return_normal(p_t, v_t):
    """Smallest push (and its face normal) whose rebound lands on the human's half; of those faces the
    one nearest the ready face (+x), then landing nearest x=0.8.
    Paddle moving at u along n: reflect in the paddle's frame. (None, None) if no push <= 2 m/s works."""
    for u in PUSHES:
        v_rel = v_t[None, :] - u * NORMALS
        vn = np.sum(v_rel * NORMALS, axis=1)
        facing = vn < 0
        V = (v_rel - vn[:, None] * NORMALS) * PADDLE_T - PADDLE_E * vn[:, None] * NORMALS + u * NORMALS
        ok, land = landings(p_t, V)
        ok &= facing
        if ok.any():  # least re-orientation from the ready face (+x), then the landing nearest x=0.8
            turn = np.arccos(np.clip(NORMALS[:, 0], -1, 1))
            score = np.where(ok, turn + 0.1 * (np.abs(land[:, 0] - 0.8) + 0.3 * np.abs(land[:, 1])), np.inf)
            return NORMALS[int(np.argmin(score))], u
    return None, None


def candidates(shot, step_s=0.02):
    """Post-bounce path points the paddle may legally be at (table clearance rule)."""
    ts, ps, vs, b = shot["ts"], shot["ps"], shot["vs"], shot["bounce"]
    out, last = [], -1.0
    for i in range(b + 1, len(ts)):
        if ts[i] - last < step_s:
            continue
        p = ps[i]
        over = p[0] >= -TABLE_X - 0.08
        if p[2] < (CLEAR_OVER if over else CLEAR_PAST) or p[0] > -0.7 or p[0] < ROBOT_X + 0.15:
            continue
        last = ts[i]
        out.append((float(ts[i]), p.copy(), vs[i].copy()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--y-off", type=float, default=0.30, help="robot base y in table frame (+ = left)")
    ap.add_argument("--latency", type=float, default=0.05, help="decode+detect+EKF+plan, s")
    ap.add_argument("--out", default="out/ping_pong/sweep.json")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    pad = Paddle()

    # ready: blade centre over the robot's end line at the table's middle, 0.30 m up, facing +x
    ready_t = np.array([-TABLE_X - 0.05, 0.0, 0.30])
    ok, q_ready, pe, ae = pad.solve(pad.table_to_world(ready_t, args.y_off), np.array([1.0, 0, 0]), pad.ik.arm_q())
    for _ in range(3):  # converge from its own answer (the first solve starts from the boot pose)
        ok, q_ready, pe, ae = pad.solve(pad.table_to_world(ready_t, args.y_off), np.array([1.0, 0, 0]), q_ready)
    print(f"ready pose ok={ok} pos_err={pe * 1e3:.1f} mm angle_err={ae:.1f} deg")
    if not ok:
        raise SystemExit("no ready pose")

    t0 = time.time()
    shots = []
    for k in range(args.shots):
        shot = make_shot(rng)
        cands = []
        seed = q_ready
        for t_c, p_t, v_t in candidates(shot):
            n_ret, push = best_return_normal(p_t, v_t)
            n_blk = np.array([-v_t[0], -v_t[1], 0.0])  # vertical face turned toward the ball ...
            n_blk /= np.linalg.norm(n_blk)
            if n_blk[0] >= math.cos(math.radians(35)):  # ... or just the ready face if it's near enough
                n_blk = np.array([1.0, 0.0, 0.0])
            off = p_t - ready_t  # the ball may hit up to OFF_CENTRE from the blade centre
            dist = np.linalg.norm(off)
            aim = ready_t.copy() if dist <= OFF_CENTRE else p_t - off / dist * OFF_CENTRE
            entry = dict(t=t_c, p=p_t.tolist(), push=push)
            for name, n in (("ret", n_ret), ("blk", n_blk)):
                if n is None:
                    continue
                n_w = n  # table and world axes are parallel
                ok, q, pe, ae = pad.solve(pad.table_to_world(aim, args.y_off), n_w, seed)
                if ok:
                    entry[name] = {j: q[j] - q_ready[j] for j in q}
                    seed = q
            if "ret" in entry or "blk" in entry:
                cands.append(entry)
        tb = float(shot["ts"][shot["bounce"]])
        shots.append(dict(speed=shot["speed"], bounce=shot["ps"][shot["bounce"]].tolist(), t_net=shot["t_net"],
                          t_bounce=tb, cands=cands, phase=float(rng.uniform(0, FRAME_DT))))
        print(f"shot {k:3d} {shot['speed']:.1f} m/s bounce y={shots[-1]['bounce'][1]:+.2f} "
              f"reachable points={len(cands)}  ({time.time() - t0:.0f} s)", flush=True)

    grid = []
    vels, accs, jerks, lags = [0.3, 0.6, 0.9, 1.2, 2.0, 3.0], [3.0, 6.0, 12.0], [40.0, 200.0], [0.05, 0.08, 0.12]
    for mode, v, a, j, lag in itertools.product(("hit", "net", "post"), vels, accs, jerks, lags):
        blk = ret = 0
        for s in shots:
            # first frame after the trigger event, then N more frames, then pipeline latency
            ev, n = {"hit": (0.0, 4), "net": (s["t_net"], 4), "post": (s["t_bounce"], 2)}[mode]
            first = s["phase"] + math.ceil((ev - s["phase"]) / FRAME_DT) * FRAME_DT
            t_commit = first + n * FRAME_DT + args.latency
            got_b = got_r = False
            for c in s["cands"]:
                for name in ("blk", "ret"):
                    if name not in c:
                        continue
                    T = max(move_time(dq, v, a, j) for dq in c[name].values())
                    if t_commit + lag + T <= c["t"]:
                        got_b = True
                        # the push has to come from joint speed (no time charged to build it up)
                        got_r = got_r or (name == "ret" and c["push"] <= LEVER * v)
            blk += got_b
            ret += got_r
        grid.append(dict(mode=mode, vel=v, acc=a, jerk=j, lag=lag, block=blk / len(shots), ret=ret / len(shots)))

    reach = sum(1 for s in shots if s["cands"]) / len(shots)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), reachable=reach, grid=grid, shots=shots), indent=1))
    print(f"\nshots with any legal reachable point: {reach:.0%}")
    print("mode  vel  acc  jerk  lag   block  return")
    for g in grid:
        if g["lag"] == 0.08 and g["acc"] != 3.0:
            print(f"{g['mode']:4s} {g['vel']:4.1f} {g['acc']:4.0f} {g['jerk']:5.0f} {g['lag']:.2f}  "
                  f"{g['block']:5.0%}  {g['ret']:5.0%}")


if __name__ == "__main__":
    main()
