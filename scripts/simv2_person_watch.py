"""Run 3 stage 3: the person watch (roplay.rally.head_depth.PersonWatch -> SafetyGate.person, the profile's
person_reach_m stop) against an animated capsule person in the twin's head depth (registered to the head colour
camera) and the chassis LiDARs. REPORT ONLY: no safety code is changed; this measures what the existing logic
does with a person-shaped, moving body instead of the 3-capsule stand-in.

Scenarios (table frame, the robot behind the -x end; 30 Hz):
  hitter      -- the procedural hitter playing strokes at their end (must never stop the arm)
  walk_right  -- someone walks up the robot's right side (y -1.3) from the far end to beside the robot
  walk_left   -- the same on the left (y +1.3)
  reach_over  -- someone beside the robot's half leans in and reaches over the table toward the paddle
  behind      -- someone walks behind the robot (only the LiDARs can see it)

Per scenario and source set (head depth / head depth + LiDARs): the true nearest body surface to the arm's
shoulder each frame, the first frame the gate refuses, the true distance then, frames with the true distance
under person_reach_m that the gate let through (misses), refusals with the true distance over reach + 0.3 m
(false stops).

    MUJOCO_GL=egl PYTHONPATH=. python scripts/simv2_person_watch.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def main():
    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally.head_depth import PersonWatch
    from roplay.rally.human import J, HumanMocap, Style, body_segments, synth_stroke
    from roplay.rally.stereo_sim import HeadDepthRenderer
    from roplay.rally.swing_read import synth_shots
    from roplay.rally.twin import RallyTwin

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="out/ping_pong/simv2/person_watch.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tw = RallyTwin(seed=2, vel_override=1.0, stand_name="rally_stand")
    names = list(tw.robot.profile.joints)
    joints = dict(zip(names, tw.robot.joint_positions(names)))
    joints.update(rp.ready_pose(tw.rally))
    p, R = tw.kin.fk(rp.ready_pose(tw.rally))
    blade, bR = tw.table.to_table(p), tw.table.rot_to_table(R)
    shoulder = np.asarray(tw.gate.shoulder_table, float)
    reach = float(tw.cfg.person_reach_m)
    prm = bp.BallParams()
    DT = 1 / 30

    # the person: a procedural hitter's clip (their stance at the start; the stroke for "hitter")
    style = Style.sample(rng)
    s0, v0, w0, _ = synth_shots(1, rng, prm)[0]
    clip = synth_stroke(np.array([1.6, 0.0, 0.25]), v0, w0, style, rng)
    stance = clip.at(-0.8)
    hip0 = (stance[J["l_hip"]] + stance[J["r_hip"]]) / 2
    stance0 = stance - [hip0[0], hip0[1], 0.0]  # hips over the origin (x, y), heights kept

    def yaw(X, a_):
        c, s = np.cos(a_), np.sin(a_)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        return X @ Rz.T

    def walk(p0, p1, speed=1.2):
        """Stance carried from p0 to p1 (x, y), facing the way they walk, a small arm swing."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = int(np.linalg.norm(p1 - p0) / speed / DT) + 1
        heading = np.arctan2(*(p1 - p0)[::-1])
        out = []
        for k in range(n + 15):
            u = min(1.0, k / max(n, 1))
            X = yaw(stance0, heading - np.pi)  # the stance faces -x: turn it to the walking direction
            sw = 0.15 * np.sin(k * DT * 2 * np.pi * 0.9)
            for side, sg in (("l", 1), ("r", -1)):
                for jn in (f"{side}_wri", f"{side}_middle", f"{side}_index", f"{side}_pinky"):
                    if jn in J:
                        X[J[jn]] += sg * sw * np.array([np.cos(heading), np.sin(heading), 0])
            xy = p0 + (p1 - p0) * u
            out.append(X + [xy[0], xy[1], 0.0])
        return out

    def reach_over():
        """Beside the robot's half (x -0.9, y -1.15), leaning in, the right hand to 15 cm over the table near the
        paddle, held, back."""
        base = yaw(stance0, np.pi / 2) + [-0.9, -1.15, 0.0]  # facing +y (toward the table)
        target = np.array([blade[0] + 0.25, blade[1] - 0.1, 0.15])
        out = []
        for k in range(150):
            t = k * DT
            u = np.clip(t / 1.5, 0, 1) if t < 3.0 else np.clip(1 - (t - 3.0) / 1.5, 0, 1)
            u = u * u * (3 - 2 * u)
            X = base.copy()
            lean = np.array([0.0, 0.25, -0.15]) * u  # the upper body leans over
            for jn in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "l_wri", "l_index", "l_middle", "l_pinky"):
                X[J[jn]] += lean
            sh = X[J["r_sho"]] + lean
            X[J["r_sho"]] = sh
            w = X[J["r_wri"]] * (1 - u) + target * u
            X[J["r_elb"]] = (sh + w) / 2 + np.array([0, 0, -0.08]) * u
            d = w - X[J["r_wri"]]
            for jn in ("r_wri", "r_index", "r_middle", "r_pinky"):
                X[J[jn]] += d
            out.append(X)
        return out

    def hitter():
        out = []
        t = -0.8
        for k in range(150):
            out.append(clip.at(((t + k * DT) + 0.8) % 1.2 - 0.8))
        return out

    scenarios = {"hitter": hitter(), "walk_right": walk((1.8, -1.3), (-1.75, -1.1)),
                 "walk_left": walk((1.8, 1.3), (-1.75, 1.1)), "reach_over": reach_over(),
                 "behind": walk((-1.9, -1.6), (-2.9, 1.6), speed=1.0)}

    def true_dist(X):
        best = np.inf
        for _, kind, p_, q_, r_, _ in body_segments(X, clip.hand, racket=False):
            s = np.linspace(0, 1, 9)[:, None]
            pts = p_[None] * (1 - s) + q_[None] * s
            best = min(best, float(np.min(np.linalg.norm(pts - shoulder, axis=1))) - r_)
        return best

    hm = HumanMocap(clip, prefix="pw_")
    hm.clip = clip
    ren = HeadDepthRenderer(tw.table, joints, seed=a.seed, extra_xml=hm.xml())
    res = {"person_reach_m": reach, "watch_radius_m": 1.6, "shoulder_table": shoulder.tolist(), "scenarios": {}}
    t0 = time.time()
    for name, frames in scenarios.items():
        head = PersonWatch(shoulder, tw.table, robot_mask=False)
        both = PersonWatch(shoulder, tw.table, robot_mask=False, sources=("lidar_front", "lidar_rear"))
        rows = []
        for k, X in enumerate(frames):
            hm.set(ren.m, ren.d, X)
            dep = ren.render(None, paddle=blade, paddle_R=bR)
            ph = head.find(dep, joints, blade, stamp=k * DT, blade_R=bR)
            pl = []
            for src in ("lidar_front", "lidar_rear"):
                pl += both.update_points(src, k * DT, ren.lidar(tw.table, src, seed=k), joints, blade, bR)
            dt_ = true_dist(X)
            rows.append({"k": k, "true_m": dt_, "head_stop": not tw.gate.person(ph).ok,
                         "all_stop": not tw.gate.person(ph + pl).ok,
                         "head_near_m": min([float(np.linalg.norm(q.pos_table_m - shoulder)) for q in ph], default=None),
                         "lidar_near_m": min([float(np.linalg.norm(q.pos_table_m - shoulder)) for q in pl], default=None)})
        summ = {"frames": len(rows), "true_min_m": round(min(r["true_m"] for r in rows), 3)}
        for key in ("head_stop", "all_stop"):
            first = next((r for r in rows if r[key]), None)
            summ[key] = {"first_stop_true_m": None if first is None else round(first["true_m"], 3),
                         "first_stop_s": None if first is None else round(first["k"] * DT, 2),
                         "misses (true < reach, no stop)": sum(1 for r in rows if r["true_m"] < reach and not r[key]),
                         "false stops (true > reach + 0.3)": sum(1 for r in rows if r["true_m"] > reach + 0.3 and r[key])}
        res["scenarios"][name] = {"summary": summ, "rows": rows}
        print(name, json.dumps(summ), round(time.time() - t0), "s", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
