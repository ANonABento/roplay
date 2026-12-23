"""pp-robotpath (12-22): does the person watch read the swinging arm / paddle as a person when the joints it masks with
are 10-30 ms off the depth frame's capture time?

The twin's depth renderer doesn't draw the robot, so the frames here are built: at each 30 Hz frame of a fast stroke
(a joint-space min-jerk from the twin rally's ready pose to a forehand contact pose, timed for a peak joint speed of
--speeds rad/s), the arm's surface (the self-filter model's own ~1 cm surface samples of every body the arm moves,
all of it: an upper bound on what the head sees) and the paddle's facing blade side and handle (5 mm grid) are placed
where the arm IS; the watch (head_depth.PersonWatch.find_points, the numpy path: the GPU path keeps the same points)
masks with the joints read --skews ms earlier / later. A frame counts when any clump survives, and as a false stop
when one is within the rally's person_reach_m of the shoulder (the gate's rule). --pad: also run with the watch's
motion pad (head_depth.PersonWatch.motion_pad_s, the fix under test) set to this many seconds.

    python scripts/analysis/pp_watch_skew.py --speeds 1.5,2.0 --skews -30,-20,-10,0,10,20,30 --out results/.../x.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def stroke(rally, speed: float):
    """(q(t) function, duration): ready -> a forehand contact pose forward of the ready blade (the first of a few offsets
    the IK reaches from the ready pose), min-jerk, the fastest joint peaking at `speed` rad/s."""
    import roplay.rally.rally_play as rp

    q0 = rp.ready_pose(rally)
    p0 = rally.table.to_table(rally.kin.fk(q0)[0])
    for off in ((0.30, -0.05, 0.10), (0.25, 0.0, 0.08), (0.20, 0.0, 0.05), (0.15, -0.10, 0.05), (0.15, 0.10, 0.0)):
        ok, q1, *_ = rally.kin.solve(rally.table.to_base(p0 + np.array(off)), rally.table.dir_to_base(rp.READY_FACE),
                                     q0, rounds=3)
        if ok:
            break
    else:
        raise SystemExit("no contact pose for the study stroke")
    dist = max(abs(q1[j] - q0[j]) for j in q0)
    T = 1.875 * dist / speed

    def q_at(t):
        u = min(1.0, max(0.0, t / T))
        s = u * u * u * (10 - 15 * u + 6 * u * u)
        return {j: q0[j] + s * (q1[j] - q0[j]) for j in q0}
    return q_at, T


def logged_strokes(files, speed: float, cap: float = 1.5, moving: float = 0.3):
    """[(q(t), t0, t1)] from twin point logs (point_log npz: t, meas; names in the matching .json or p000.json): each
    log's measured arm path, played speed / cap times faster (the same path at a higher speed), over the span where a
    joint moves faster than `moving` rad/s."""
    out = []
    for f in files:
        f = Path(f)
        meta = f.with_suffix(".json") if f.with_suffix(".json").exists() else f.parent / "p000.json"
        names = json.loads(meta.read_text())["names"]
        z = np.load(f)
        t, m = z["t"] - z["t"][0], z["meas"]
        if len(t) < 3:
            continue
        v = np.abs(np.diff(m, axis=0)) / np.maximum(np.diff(t), 1e-6)[:, None]
        mv = np.flatnonzero(v.max(axis=1) > moving)
        if not len(mv) or v.max() < 0.8 * cap:
            continue
        k = speed / cap
        ts = t / k

        def q_at(x, ts=ts, m=m, names=names):
            return {n: float(np.interp(x, ts, m[:, i])) for i, n in enumerate(names)}
        out.append((q_at, float(ts[mv[0]]), float(ts[mv[-1] + 1])))
    return out


def arm_points(R, joints, bodies) -> np.ndarray:
    """base_link points on the moving bodies' surfaces (self-filter samples) at `joints`."""
    import mujoco

    sf = R.self_filter
    m, d = sf.m, sf.d
    d.qpos[:] = m.qpos0
    names = {m.joint(i).name for i in range(m.njnt)}
    for n, v in joints.items():
        if n in names:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_kinematics(m, d)
    P = np.concatenate([b.surface @ d.xmat[b.bid].reshape(3, 3).T + d.xpos[b.bid] for b in bodies])
    return P - np.array([0.0, 0.0, R.base_z])


def moving_bodies(R, qa, qb):
    import mujoco

    sf = R.self_filter
    m, d = sf.m, sf.d
    pos = []
    for q in (qa, qb):
        d.qpos[:] = m.qpos0
        for n, v in q.items():
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_kinematics(m, d)
        pos.append(d.xpos.copy())
    return [b for b in sf.bodies if np.linalg.norm(pos[0][b.bid] - pos[1][b.bid]) > 0.01]


def paddle_points(watch, blade_t, R_t, step: float = 0.005) -> np.ndarray:
    """Table-frame points: the blade's facing side and the handle's (a grid), at blade centre / rotation."""
    bx, by, bz = watch.blade_box
    hx, hy, _ = watch.handle_box
    pts = []
    for (cx, cy), (sx, sy) in (((0.0, 0.0), (bx, by)), ((0.0, -(by + hy) / 2), (hx, hy))):
        u, v = np.meshgrid(np.arange(-sx / 2, sx / 2 + 1e-9, step), np.arange(-sy / 2, sy / 2 + 1e-9, step))
        loc = np.stack([cx + u.ravel(), cy + v.ravel(), np.full(u.size, bz / 2)], 1)
        pts.append(loc @ np.asarray(R_t).T + blade_t)
    return np.concatenate(pts)


def run(speeds, skews, pad: float, fps: float = 30.0, traj=None) -> dict:
    from roplay.rally.head_depth import _robot
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, vel_override=max(speeds) + 0.5)
    rally = tw.rally
    R = _robot()
    reach = float(rally.cfg.person_reach_m)
    out = {"reach_m": reach, "fps": fps, "pad_s": pad, "cells": []}
    base = {j: v for j, v in zip(tw.robot.profile.joints, tw.robot.joint_positions(list(tw.robot.profile.joints)))}
    for speed in speeds:
        if traj:
            strokes = logged_strokes(traj, speed)
        else:
            q_at0, T = stroke(rally, speed)
            strokes = [(q_at0, 0.0, T)]
        for skew in skews:
            for p in ((0.0, pad) if pad > 0 else (0.0,)):
                cells = [_cell(rally, R, base, q_at, t0, t1, speed, skew, p, fps, reach) for q_at, t0, t1 in strokes]
                cell = {"speed": speed, "skew_ms": skew, "pad_s": p, "strokes": len(cells),
                        **{k: sum(c[k] for c in cells) for k in ("frames", "frames_with_clump", "false_stops")},
                        "nearest_m": min([c["nearest_m"] for c in cells if c["nearest_m"] is not None], default=None),
                        "where": {w: sum(c["where"].get(w, 0) for c in cells) for w in ("arm", "paddle")},
                        "blade_speed_p90": round(float(np.percentile([c["blade_v_p90"] for c in cells], 90)), 2)}
                out["cells"].append(cell)
                print(json.dumps(cell), flush=True)
    return out


def _cell(rally, R, base, q_at, t0, t1, speed, skew, p, fps, reach) -> dict:
    from roplay.rally.head_depth import PersonWatch

    bodies = moving_bodies(R, q_at(t0), q_at(t1))
    ts = np.arange(t0, t1 + 1e-9, 1.0 / fps)
    w = PersonWatch(rally.gate.shoulder_table, rally.table, keep_s=1e9, gpu=False)
    w.motion_pad_s = p
    frames = hits = stops = 0
    nearest, where, bv = [], {}, []
    prev_bt = None
    for t in ts:
        q_true = {**base, **q_at(t)}
        q_read = {**base, **q_at(t - skew * 1e-3)}
        arm = {j: q_true[j] for j in rally.names}
        pos, Rb = rally.kin.fk(arm)
        bt, Rt = rally.table.to_table(pos), rally.table.rot_to_table(Rb)
        if prev_bt is not None:
            bv.append(float(np.linalg.norm(bt - prev_bt)) * fps)
        prev_bt = bt
        pos_r, Rb_r = rally.kin.fk({j: q_read[j] for j in rally.names})
        pb = np.concatenate([arm_points(R, q_true, bodies), (paddle_points(w, bt, Rt) - rally.table.t) @ rally.table.R])
        pts = w.find_points(pb, q_read, rally.table.to_table(pos_r), float(t), rally.table.rot_to_table(Rb_r),
                            source="head_depth")
        frames += 1
        if pts:
            hits += 1
            d = min(float(np.linalg.norm(x.pos_table_m - w.shoulder)) for x in pts)
            nearest.append(d)
            stops += d < reach
            for x in pts:
                k = "paddle" if np.linalg.norm(x.centre_table_m - bt) < 0.2 else "arm"
                where[k] = where.get(k, 0) + 1
    return {"frames": frames, "frames_with_clump": hits, "false_stops": stops,
            "nearest_m": round(min(nearest), 3) if nearest else None, "where": where,
            "blade_v_p90": float(np.percentile(bv, 90)) if bv else 0.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", default="1.5,2.0")
    ap.add_argument("--skews", default="-30,-20,-10,0,10,20,30")
    ap.add_argument("--pad", type=float, default=0.0)
    ap.add_argument("--traj", nargs="*", default=None, help="twin point logs (npz) to take the strokes from (default: a "
                    "synthetic min-jerk stroke from the ready pose)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run([float(x) for x in a.speeds.split(",")], [float(x) for x in a.skews.split(",")], a.pad, traj=a.traj)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
